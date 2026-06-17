import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import hashlib
import pickle
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from src.models.sentiment_model import load_sentiment_model

# Import surprise if available, otherwise define a placeholder
try:
    import surprise
except ImportError:
    surprise = None

class RecommenderBackend:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.df_items = None
        self.df_unique_items = None
        self.item_embeddings = None
        
        # Models
        self.svd_model = None
        self.user_encoder = None
        self.item_encoder = None
        
        self.search_tokenizer = None
        self.search_model = None
        self.sent_tokenizer = None
        self.sent_model = None
        
        self.load_data()
        self.init_models()
        self.load_embeddings()

    def load_data(self):
        if os.path.exists("amazon_fashion_1000.csv"):
            self.df_items = pd.read_csv("amazon_fashion_1000.csv")
            self.df_unique_items = self.df_items.drop_duplicates(subset=['item_id']).reset_index(drop=True)
        else:
            raise FileNotFoundError("Không tìm thấy file amazon_fashion_1000.csv")

    def init_models(self):
        # --- LOAD SVD MODEL & ENCODERS ---
        model_dir = os.path.join("outputs", "models")
        svd_path = os.path.join(model_dir, "svd_model.pkl")
        user_enc_path = os.path.join(model_dir, "user_encoder.pkl")
        item_enc_path = os.path.join(model_dir, "item_encoder.pkl")
        
        if os.path.exists(svd_path):
            try:
                with open(svd_path, 'rb') as f:
                    self.svd_model = pickle.load(f)
                if os.path.exists(user_enc_path):
                    with open(user_enc_path, 'rb') as f:
                        self.user_encoder = pickle.load(f)
                if os.path.exists(item_enc_path):
                    with open(item_enc_path, 'rb') as f:
                        self.item_encoder = pickle.load(f)
            except Exception as e:
                print(f"Error loading SVD model: {e}")

        # --- OTHER MODELS (Search & Sentiment) ---
        try:
            self.search_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            self.search_model = AutoModel.from_pretrained("distilbert-base-uncased")
        except Exception:
            self.search_tokenizer, self.search_model = "Dummy", "Dummy"

        sent_path = os.path.join("outputs", "models", "sentiment_distilbert_best.pt")
        try:
            self.sent_tokenizer, self.sent_model = load_sentiment_model(sent_path, self.device)
        except Exception:
            self.sent_tokenizer, self.sent_model = "Dummy", "Dummy"

    def load_embeddings(self):
        embeddings_path = "item_embeddings_title_only.npy"
        if os.path.exists(embeddings_path):
            self.item_embeddings = np.load(embeddings_path)
        else:
            if self.search_model != "Dummy":
                texts = self.df_unique_items['title'].fillna("").tolist()
                batch_size = 32
                all_embeddings = []
                with torch.no_grad():
                    for i in range(0, len(texts), batch_size):
                        inputs = self.search_tokenizer(texts[i:i+batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt")
                        if hasattr(self.search_model, 'to'): self.search_model.to(self.device); inputs = {k: v.to(self.device) for k, v in inputs.items()}
                        cls_embeddings = self.search_model(**inputs).last_hidden_state[:, 0, :].cpu().numpy()
                        all_embeddings.append(cls_embeddings)
                self.item_embeddings = np.vstack(all_embeddings)
                np.save(embeddings_path, self.item_embeddings)

    def get_trending_items(self, top_n=5):
        return self.df_items.drop_duplicates(subset=['item_id']).sort_values(
            by=['rating', 'interaction_count'], ascending=[False, False]
        ).head(top_n)

    def get_user_history(self, user_id):
        return self.df_items[self.df_items['user_id'] == user_id]

    def get_svd_scores(self, user_id, item_ids):
        """
        Tính điểm dự đoán sử dụng mô hình SVD.
        """
        if self.svd_model is None or self.user_encoder is None or self.item_encoder is None:
            # Fallback to random if model not loaded
            np.random.seed(int(hashlib.sha256(str(user_id).encode()).hexdigest(), 16) % (10**8))
            return np.random.rand(len(item_ids)) * 0.75 + 0.1
        
        scores = []
        try:
            # Nếu user_id chưa có trong encoder (new user), dùng mặc định của surprise
            try:
                # Kiểm tra nếu user_encoder có phương thức transform (LabelEncoder)
                if hasattr(self.user_encoder, 'transform'):
                    u_idx = self.user_encoder.transform([user_id])[0]
                else: # Giả định là dict
                    u_idx = self.user_encoder.get(user_id, None)
            except:
                u_idx = None

            for iid in item_ids:
                try:
                    if hasattr(self.item_encoder, 'transform'):
                        i_idx = self.item_encoder.transform([iid])[0]
                    else: # Giả định là dict
                        i_idx = self.item_encoder.get(iid, None)
                    
                    if u_idx is not None and i_idx is not None:
                        # Surprise predict(uid, iid)
                        # Lưu ý: SVD model của surprise estimate rating thường từ 1-5
                        # Normalize về 0-1 để khớp với logic cũ của NCF
                        pred = self.svd_model.predict(u_idx, i_idx).est
                        score = (pred - 1) / 4.0 
                    else:
                        score = 0.5 # Default score for cold start
                except:
                    score = 0.5
                scores.append(score)
        except Exception as e:
            print(f"Lỗi khi tính điểm SVD: {e}")
            return np.random.rand(len(item_ids)) * 0.5
            
        return np.array(scores)

    def apply_sentiment_weight(self, base_scores, sentiments, impact_factor=0.8):
        adjusted_scores = np.copy(base_scores)
        for i, sent in enumerate(sentiments):
            sent_lower = str(sent).strip().lower()
            if 'positive' in sent_lower:
                boost = 1.0 + (impact_factor * 0.15)
                adjusted_scores[i] = min(1.0, adjusted_scores[i] * boost)
            elif 'negative' in sent_lower:
                penalty = 1.0 - (impact_factor * 0.8)
                adjusted_scores[i] = adjusted_scores[i] * max(0.1, penalty)
        return adjusted_scores

    def search_products(self, query, user_id="GUEST", top_k=5, impact_factor=0.8):
        words = query.lower().strip().split()
        if not words: return pd.DataFrame()
        def match_score(title):
            t = str(title).lower()
            return sum(1 for w in words if w in t) / len(words)
        df_res = self.df_unique_items.copy()
        df_res['match_score'] = df_res['title'].apply(match_score)
        df_filtered = df_res[df_res['match_score'] > 0].copy()
        if df_filtered.empty: return pd.DataFrame()
        base_svd = self.get_svd_scores(user_id, df_filtered['item_id'].values)
        adjusted_svd = self.apply_sentiment_weight(base_svd, df_filtered['sentiment'].values, impact_factor)
        df_filtered['ncf_score'] = adjusted_svd # Giữ tên cột ncf_score để không phải sửa app.py quá nhiều
        df_filtered['score'] = (0.7 * df_filtered['match_score']) + (0.3 * df_filtered['ncf_score'])
        return df_filtered.sort_values(by=['score', 'ncf_score'], ascending=[False, False]).head(top_k)

    def get_similar_items(self, target_item_id, top_n=5):
        idx_list = self.df_unique_items[self.df_unique_items['item_id'] == target_item_id].index
        if len(idx_list) == 0: return self.df_unique_items.sample(top_n)
        target_idx = idx_list[0]
        if self.item_embeddings is None: return self.df_unique_items.sample(top_n)
        target_vec = self.item_embeddings[target_idx].reshape(1, -1)
        sim_scores = cosine_similarity(target_vec, self.item_embeddings).flatten()
        df_sim = self.df_unique_items.copy()
        df_sim['sim_score'] = (sim_scores + 1) / 2
        category = self.df_unique_items.loc[target_idx, 'category']
        df_sim = df_sim[(df_sim['item_id'] != target_item_id) & (df_sim['category'] == category)]
        return df_sim.sort_values(by='sim_score', ascending=False).head(top_n)

    def get_cross_category_suggestions(self, target_item_id, top_n=3):
        idx_list = self.df_unique_items[self.df_unique_items['item_id'] == target_item_id].index
        if len(idx_list) == 0: return self.df_unique_items.sample(top_n)
        target_idx = idx_list[0]
        target_cat = self.df_unique_items.loc[target_idx, 'category']
        if self.item_embeddings is None:
            return self.df_unique_items[self.df_unique_items['category'] != target_cat].sample(top_n)
        target_vec = self.item_embeddings[target_idx].reshape(1, -1)
        sim_scores = cosine_similarity(target_vec, self.item_embeddings).flatten()
        df_sim = self.df_unique_items.copy()
        df_sim['sim_score'] = (sim_scores + 1) / 2
        df_diff_cat = df_sim[df_sim['category'] != target_cat].copy()
        return df_diff_cat.sort_values(by=['sim_score', 'rating'], ascending=False).head(top_n)

    def predict_sentiment(self, text):
        if self.sent_model == "Dummy":
            pos_words = ['good', 'great', 'love', 'nice']
            neg_words = ['bad', 'terrible', 'hate']
            t = text.lower()
            pos_c = sum(1 for w in pos_words if w in t)
            neg_c = sum(1 for w in neg_words if w in t)
            if pos_c > neg_c: return "Positive"
            if neg_c > pos_c: return "Negative"
            return "Neutral"
        inputs = self.sent_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(self.device)
        with torch.no_grad():
            outputs = self.sent_model(inputs["input_ids"], inputs["attention_mask"])
            predicted_class_id = torch.argmax(outputs, dim=1).item()
        label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        return label_map.get(predicted_class_id, "Neutral")

    def get_cumulative_reranked_scores(self, user_id, df, pos_items, neg_items, impact_factor=0.8):
        if self.item_embeddings is None or (not pos_items and not neg_items) or df.empty:
            return df
        scores = df['score'].values.astype(float)
        df_indices = [self.df_unique_items[self.df_unique_items['item_id'] == iid].index[0] for iid in df['item_id']]
        current_embeddings = self.item_embeddings[df_indices]
        for p_id in pos_items:
            idx_list = self.df_unique_items[self.df_unique_items['item_id'] == p_id].index
            if len(idx_list) > 0:
                p_idx = idx_list[0]
                vec = self.item_embeddings[p_idx].reshape(1, -1)
                sims = cosine_similarity(vec, current_embeddings).flatten()
                scores = scores * (1.0 + 0.3 * sims)
        for n_id in neg_items:
            idx_list = self.df_unique_items[self.df_unique_items['item_id'] == n_id].index
            if len(idx_list) > 0:
                n_idx = idx_list[0]
                vec = self.item_embeddings[n_idx].reshape(1, -1)
                sims = cosine_similarity(vec, current_embeddings).flatten()
                scores = scores * (1.0 - 0.7 * sims)
        df['score'] = scores
        return df

    def get_personalized_recommendations(self, user_id, top_k=6, pos_items=[], neg_items=[], impact_factor=0.8, diversity=True):
        df_res = self.df_unique_items.copy()
        item_ids = df_res['item_id'].values
        base_scores = self.get_svd_scores(user_id, item_ids)
        adjusted_scores = self.apply_sentiment_weight(base_scores, df_res['sentiment'].values, impact_factor)
        df_res['score'] = adjusted_scores
        df_res = self.get_cumulative_reranked_scores(user_id, df_res, pos_items, neg_items, impact_factor)
        df_res = df_res.sort_values(by='score', ascending=False)
        if diversity:
            final_list = []
            category_counts = {}
            for _, row in df_res.iterrows():
                cat = row['category']
                count = category_counts.get(cat, 0)
                penalty = 1.0
                if count >= 2:
                    penalty = 0.85
                row['score'] = row['score'] * penalty
                final_list.append(row)
                category_counts[cat] = count + 1
            df_res = pd.DataFrame(final_list).sort_values(by='score', ascending=False)
        return df_res.head(top_k)

    def get_product_reviews(self, item_id):
        """
        Lấy toàn bộ đánh giá của một sản phẩm từ tập dữ liệu.
        """
        reviews = self.df_items[self.df_items['item_id'] == item_id].copy()
        # Chuyển đổi sang danh sách dict để frontend dễ xử lý
        return reviews[['review_title', 'description', 'rating', 'sentiment', 'user_id']].to_dict('records')
