import streamlit as st
import pandas as pd
import numpy as np
import os
from src.engine.backend import RecommenderBackend

# ==========================================
# 1. CẤU HÌNH GIAO DIỆN PREMIUM
# ==========================================
st.set_page_config(page_title="Aurora Fashion AI", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
    .main { background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%); color: white; }
    .stCard {
        background: rgba(255, 255, 255, 0.05); backdrop-filter: blur(12px); border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1); padding: 20px; transition: all 0.3s ease;
        margin-bottom: 20px; height: 100%; display: flex; flex-direction: column;
    }
    .stCard:hover { transform: translateY(-5px); border-color: #6366f1; box-shadow: 0 10px 30px -5px rgba(99, 102, 241, 0.4); }
    .product-title { font-size: 1rem; font-weight: 600; color: #f8fafc; height: 2.5em; overflow: hidden; margin-top: 10px; }
    .product-price { color: #818cf8; font-size: 1.1rem; font-weight: 700; margin-top: 5px; }
    .history-item { background: rgba(30, 41, 59, 0.5); padding: 10px; border-radius: 10px; border-left: 4px solid #4ade80; margin-bottom: 10px; }
    .comment-item { background: rgba(255, 255, 255, 0.03); border-left: 3px solid #6366f1; padding: 12px; border-radius: 8px; margin-top: 10px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. STATE MANAGEMENT
# ==========================================
if 'backend' not in st.session_state:
    with st.spinner("Đang khởi động AI Engine..."):
        st.session_state.backend = RecommenderBackend()

if 'logged_in' not in st.session_state: st.session_state.logged_in = False
if 'user_id' not in st.session_state: st.session_state.user_id = None
if 'view_mode' not in st.session_state: st.session_state.view_mode = "grid"
if 'selected_product_id' not in st.session_state: st.session_state.selected_product_id = None
if 'page_number' not in st.session_state: st.session_state.page_number = 1
if 'pos_interactions' not in st.session_state: st.session_state.pos_interactions = []
if 'neg_interactions' not in st.session_state: st.session_state.neg_interactions = []
if 'comments_db' not in st.session_state: st.session_state.comments_db = {}
if 'user_history' not in st.session_state: st.session_state.user_history = []

# Caching for randomized blocks to ensure button keys persist during rerun
if 'social_cache' not in st.session_state: st.session_state.social_cache = None
if 'stand_sim_cache' not in st.session_state: st.session_state.stand_sim_cache = None

backend = st.session_state.backend

# ==========================================
# 3. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("<h1 style='color:#a855f7;'>Recommender</h1>", unsafe_allow_html=True)
    user_list = backend.df_items['user_id'].unique().tolist()
    
    if not st.session_state.logged_in:
        selected_user = st.selectbox("Đăng nhập User:", ["GUEST"] + user_list)
        if st.button("Đăng nhập", use_container_width=True):
            if selected_user != "GUEST":
                st.session_state.logged_in = True
                st.session_state.user_id = selected_user
                st.session_state.user_history = backend.get_user_history(selected_user).to_dict('records')
            st.rerun()
    else:
        st.success(f"Xin chào {st.session_state.user_id[:10]}...")
        if st.button("Đăng xuất", use_container_width=True):
            st.session_state.__delitem__('logged_in'); st.session_state.__delitem__('user_id'); st.rerun()

    st.markdown("---")
    st.header("Cài đặt")
    items_per_page = st.slider("Sản phẩm/Trang:", 3, 12, 6)
    # Ẩn bỏ thanh phạt cảm xúc theo yêu cầu, sử dụng mặc định 0.8
    sentiment_impact = 0.8
    
    if st.button("Về Trang Chủ", type="primary"):
        st.session_state.view_mode = "grid"
        st.session_state.selected_product_id = None
        st.rerun()

# ==========================================
# 4. RENDERING HELPERS
# ==========================================
def render_product_card(row, key_prefix):
    with st.container():
        st.markdown(f"""
        <div class="stCard">
            <img src="https://picsum.photos/seed/{row['item_id']}/400/500" style="width:100%; border-radius:12px; aspect-ratio:4/5; object-fit:cover;">
            <div class="product-title">{row['title']}</div>
            <div class="product-price">$ {np.random.randint(20, 200)}.99</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Xem chi tiết", key=f"{key_prefix}_{row['item_id']}"):
            st.session_state.selected_product_id = row['item_id']
            st.session_state.view_mode = "detail"
            st.rerun()

# --- MODE: DETAIL VIEW ---
if st.session_state.view_mode == "detail" and st.session_state.selected_product_id:
    p_id = st.session_state.selected_product_id
    p_row = backend.df_unique_items[backend.df_unique_items['item_id'] == p_id].iloc[0]
    
    st.markdown(f"### {p_row['title']}")
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.image(f"https://picsum.photos/seed/{p_id}/600/800", use_container_width=True)
        st.markdown("#### Thường được mua cùng")
        # Tăng lên 3 sản phẩm và hiển thị thêm thông tin
        cross_items = backend.get_cross_category_suggestions(p_id, top_n=3)
        
        # Hiển thị dạng lưới 1 hàng, mỗi hàng 3 sp
        for row_idx in range(0, 3, 3):
            cols = st.columns(3)
            for i, col in enumerate(cols):
                item_idx = row_idx + i
                if item_idx < len(cross_items):
                    s = cross_items.iloc[item_idx]
                    with col:
                        st.image(f"https://picsum.photos/seed/{s['item_id']}/150/150", use_container_width=True)
                        st.markdown(f"<div style='font-size:0.8rem; font-weight:600; line-height:1.2; height:2.4em; overflow:hidden;'>{s['title']}</div>", unsafe_allow_html=True)
                        st.markdown(f"<p style='font-size:0.7rem; color:#818cf8; margin-bottom:5px;'>{s['category']}</p>", unsafe_allow_html=True)
                        if st.button("Xem", key=f"det_cross_{s['item_id']}"):
                            st.session_state.selected_product_id = s['item_id']; st.rerun()

    with col2:
        st.markdown(f"**Danh mục:** `{p_row['category']}`")
        
        st.markdown("---")
        # --- PHẦN ĐÁNH GIÁ TỪ DATASET ---
        st.markdown("#### Đánh giá từ khách hàng")
        dataset_reviews = backend.get_product_reviews(p_id)
        
        if dataset_reviews:
            # Phân trang đánh giá (mỗi trang hiển thị 1 cái cho gọn)
            rev_per_page = 1
            total_rev_pages = (len(dataset_reviews) // rev_per_page) + (1 if len(dataset_reviews) % rev_per_page > 0 else 0)
            
            # Key riêng cho mỗi sp để không bị nhảy trang lung tung
            rev_page_key = f"rev_p_{p_id}"
            if rev_page_key not in st.session_state: st.session_state[rev_page_key] = 1
            
            curr_rev_idx = st.session_state[rev_page_key] - 1
            rev = dataset_reviews[curr_rev_idx]
            
            # Hiển thị Item Review
            st.markdown(f"**Tiêu đề:** {rev.get('review_title', 'Không có tiêu đề')}")
            
            body = rev.get('description', '')
            # Xử lý xuống dòng HTML <br /> trong dữ liệu
            body_clean = body.replace("<br />", "\n")
            
            # Truncate logic
            limit = 300
            if len(body_clean) > limit:
                expander = st.expander("Xem nội dung đánh giá...")
                with expander:
                    st.write(body_clean)
                st.markdown(f"*{body_clean[:limit]}...*")
            else:
                st.markdown(f"*{body_clean}*")
            
            # Phân trang nội bộ
            if total_rev_pages > 1:
                r_c1, r_c2, r_c3 = st.columns([1, 2, 1])
                if r_c1.button("Trước", key=f"rev_prev_{p_id}") and st.session_state[rev_page_key] > 1:
                    st.session_state[rev_page_key] -= 1; st.rerun()
                with r_c2: st.markdown(f"<p style='text-align:center; font-size:0.8rem;'>Đánh giá {st.session_state[rev_page_key]} / {total_rev_pages}</p>", unsafe_allow_html=True)
                if r_c3.button("Sau", key=f"rev_next_{p_id}") and st.session_state[rev_page_key] < total_rev_pages:
                    st.session_state[rev_page_key] += 1; st.rerun()
        else:
            st.info("Sản phẩm chưa có đánh giá chi tiết.")

        st.markdown("---")
        btn_buy, btn_close = st.columns(2)
        if btn_buy.button("MUA HÀNG NGAY", type="primary", use_container_width=True):
            st.session_state.user_history.insert(0, p_row.to_dict())
            if p_id not in st.session_state.pos_interactions: st.session_state.pos_interactions.append(p_id)
            # Reset cache because history changed
            st.session_state.social_cache = None
            st.success("Đã mua thành công!")
            
        if btn_close.button("Đóng chi tiết", use_container_width=True):
            st.session_state.view_mode = "grid"; st.rerun()

        st.markdown("### Bình luận")
        comments = st.session_state.comments_db.get(p_id, [])
        for c in reversed(comments):
            st.markdown(f"<div class='comment-item'><b>{c['user']}</b> ({c['sent']})<br>{c['text']}</div>", unsafe_allow_html=True)
        
        new_text = st.text_area("Để lại bình luận...")
        if st.button("Gửi bình luận"):
            if new_text:
                sent = backend.predict_sentiment(new_text)
                if p_id not in st.session_state.comments_db: st.session_state.comments_db[p_id] = []
                st.session_state.comments_db[p_id].append({"user": "Bạn", "text": new_text, "sent": sent})
                if "Positive" in sent:
                    if p_id not in st.session_state.pos_interactions: st.session_state.pos_interactions.append(p_id)
                    st.session_state.social_cache = None
                elif "Negative" in sent:
                    if p_id not in st.session_state.neg_interactions: st.session_state.neg_interactions.append(p_id)
                    st.session_state.social_cache = None
                st.rerun()

# --- MODE: GRID VIEW ---
else:
    st.markdown("""<h1 style="background: linear-gradient(90deg, #6366f1, #a855f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 3rem; font-weight: 800; margin-bottom:0;">Trendsetter AI</h1>""", unsafe_allow_html=True)
    
    if not st.session_state.logged_in:
        st.markdown("## Sản phẩm Xu hướng (Cold-Start)")
        trending = backend.get_trending_items(top_n=items_per_page)
        cols = st.columns(3)
        for i, (_, row) in enumerate(trending.iterrows()):
            with cols[i % 3]: render_product_card(row, "guest")
    else:
        tab1, tab2, tab3, tab4 = st.tabs(["Khám Phá", "Tìm Kiếm", "Tương Tự", "Cùng Gu"])
        
        with tab1:
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown("#### Gợi ý AI (Đa dạng hóa danh mục)")
                recs = backend.get_personalized_recommendations(
                    st.session_state.user_id, top_k=24,
                    pos_items=st.session_state.pos_interactions,
                    neg_items=st.session_state.neg_interactions,
                    impact_factor=sentiment_impact,
                    diversity=True # Kích hoạt đa dạng hóa
                )
                start = (st.session_state.page_number - 1) * items_per_page
                p_items = recs.iloc[start : start + items_per_page]
                g_cols = st.columns(min(3, items_per_page))
                for i, (_, r) in enumerate(p_items.iterrows()):
                    with g_cols[i % 3]: render_product_card(r, "home")
                st.markdown("---")
                total_pages = (len(recs) // items_per_page) + (1 if len(recs) % items_per_page > 0 else 0)
                pag_col1, pag_col2, pag_col3 = st.columns([1, 1, 1])
                
                if pag_col1.button("Trước", use_container_width=True) and st.session_state.page_number > 1:
                    st.session_state.page_number -= 1; st.rerun()
                
                with pag_col2:
                    st.markdown(f"<p style='text-align: center; margin-top: 5px; font-weight: 600; color: #818cf8;'>Trang {st.session_state.page_number} / {total_pages}</p>", unsafe_allow_html=True)
                
                if pag_col3.button("Sau", use_container_width=True) and st.session_state.page_number < total_pages:
                    st.session_state.page_number += 1; st.rerun()
            with c2:
                st.markdown("#### Lịch sử")
                for h in st.session_state.user_history[:5]:
                    st.markdown(f"<div class='history-item'><b>{h['title'][:25]}...</b></div>", unsafe_allow_html=True)

        with tab2:
            query = st.text_input("Bạn đang tìm gì?")
            if query:
                s_res = backend.search_products(query, st.session_state.user_id, top_k=12)
                s_res = backend.get_cumulative_reranked_scores(st.session_state.user_id, s_res, st.session_state.pos_interactions, st.session_state.neg_interactions)
                s_res = s_res.sort_values(by='score', ascending=False)
                scols = st.columns(3)
                for i, (_, r) in enumerate(s_res.iterrows()):
                    with scols[i % 3]: render_product_card(r, "search")

        with tab3:
            st.subheader("Khám phá sản phẩm tương quan")
            
            # Thêm phần nhập text để lọc tên sản phẩm
            title_search = st.text_input("Nhập tên sản phẩm để tìm mốc gợi ý:", "")
            all_titles = backend.df_unique_items['title'].tolist()
            
            # Lọc danh sách chọn dựa trên text input
            filtered_titles = [t for t in all_titles if title_search.lower() in t.lower()] if title_search else all_titles
            
            if not filtered_titles:
                st.warning("Không tìm thấy sản phẩm nào khớp với từ khóa.")
                sel_title = None
            else:
                sel_title = st.selectbox("Chọn một sản phẩm từ danh sách đã lọc:", filtered_titles)
            
            if sel_title and st.button("Tìm sản phẩm tương tự", type="primary"):
                sel_row = backend.df_unique_items[backend.df_unique_items['title'] == sel_title].iloc[0]
                st.session_state.stand_sim_cache = backend.get_similar_items(sel_row['item_id'], top_n=6)
            
            if st.session_state.stand_sim_cache is not None:
                sims = st.session_state.stand_sim_cache
                sim_cols = st.columns(3)
                for i, (_, r) in enumerate(sims.iterrows()):
                    with sim_cols[i % 3]: render_product_card(r, "standalone_sim")

        with tab4:
            st.markdown("#### Khách hàng tương tự cũng thích")
            # Cache social items to fix button interaction bug
            if st.session_state.social_cache is None:
                social_items = backend.df_unique_items[backend.df_unique_items['rating'] >= 4.0].sample(12)
                social_ids = social_items['item_id'].values
                svd_soc = backend.get_svd_scores(st.session_state.user_id, social_ids)
                social_items['score'] = svd_soc
                social_items = backend.get_cumulative_reranked_scores(st.session_state.user_id, social_items, st.session_state.pos_interactions, st.session_state.neg_interactions)
                st.session_state.social_cache = social_items.sort_values(by='score', ascending=False).head(items_per_page)
            
            soc_items = st.session_state.social_cache
            soc_cols = st.columns(3)
            for i, (_, r) in enumerate(soc_items.iterrows()):
                with soc_cols[i % 3]: render_product_card(r, "social")