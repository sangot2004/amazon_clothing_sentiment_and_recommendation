import torch
import torch.nn as nn
from transformers import AutoTokenizer, DistilBertModel

class DistilBertForSentiment(nn.Module):
    """
    Mô hình DistilBERT tùy chỉnh cho bài toán Phân tích cảm xúc (3 nhãn).
    Khớp chính xác với kiến trúc trong file test.py.
    """
    def __init__(self, model_name="distilbert-base-uncased", num_classes=3, dropout=0.3):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids = input_ids,
            attention_mask = attention_mask
        )
        # Lấy [CLS] token (index 0) làm sentence representation
        cls_output = outputs.last_hidden_state[:, 0, :] 
        cls_output = self.dropout(cls_output)
        logits = self.fc(cls_output) 
        return logits

def load_sentiment_model(model_path, device):
    """
    Khởi tạo và load trọng số cho mô hình.
    """
    BASE_MODEL = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = DistilBertForSentiment(BASE_MODEL, num_classes=3)
    
    if model_path and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    
    model.to(device)
    model.eval()
    return tokenizer, model

import os
