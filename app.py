import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertTokenizer
from torchvision import models, transforms
from PIL import Image
import gradio as gr
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1. MODEL ARCHITECTURE (must match training code exactly)
# ─────────────────────────────────────────────────────────────────────────────

class VisualEncoder(nn.Module):
    def __init__(self, freeze=False):
        super().__init__()
        vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(*list(vit.children())[:-1])      # must match training code
        self.vit     = vit
        if freeze:
            for param in self.vit.parameters():
                param.requires_grad = False

    def forward(self, images):
        x = self.vit._process_input(images)
        n = x.shape[0]
        cls_tokens = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.vit.encoder(x)
        return x[:, 0]


class TextEncoder(nn.Module):
    def __init__(self, freeze=False):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        if freeze:
            for param in self.bert.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]


class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8, dropout=0.3):
        super().__init__()
        self.image_to_text = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.text_to_image = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1   = nn.LayerNorm(embed_dim)
        self.norm2   = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, img_emb, txt_emb):
        img = img_emb.unsqueeze(1)
        txt = txt_emb.unsqueeze(1)
        img_attended, _ = self.image_to_text(query=img, key=txt, value=txt)
        img_out = self.norm1(img_emb + self.dropout(img_attended.squeeze(1)))
        txt_attended, _ = self.text_to_image(query=txt, key=img, value=img)
        txt_out = self.norm2(txt_emb + self.dropout(txt_attended.squeeze(1)))
        return torch.cat([img_out, txt_out], dim=-1)


class FakeNewsDetector(nn.Module):
    def __init__(self, freeze_encoders=False):
        super().__init__()
        self.visual_encoder = VisualEncoder(freeze=freeze_encoders)
        self.text_encoder   = TextEncoder(freeze=freeze_encoders)
        self.fusion         = CrossAttentionFusion(embed_dim=768)
        self.classifier     = nn.Sequential(
            nn.Linear(1536, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2)
        )

    def forward(self, images, input_ids, attention_mask):
        img_emb = self.visual_encoder(images)
        txt_emb = self.text_encoder(input_ids, attention_mask)
        fused   = self.fusion(img_emb, txt_emb)
        return self.classifier(fused)


# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD MODEL & TOKENIZER
# ─────────────────────────────────────────────────────────────────────────────

device    = torch.device("cpu")                                        # HF Spaces free tier = CPU
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

model = FakeNewsDetector(freeze_encoders=False).to(device)
model.load_state_dict(torch.load("best_model.pt", map_location=device))
model.eval()
print("✅ Model loaded!")

# ─────────────────────────────────────────────────────────────────────────────
# 3. PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def predict(image, headline):
    if image is None or not headline.strip():
        return "⚠️ Please provide both an image and a headline.", "", ""

    # Process image
    img   = Image.fromarray(image).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    # Process text
    enc  = tokenizer(headline, max_length=128, padding="max_length",
                     truncation=True, return_tensors="pt")
    ids  = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)

    # Predict
    with torch.no_grad():
        logits = model(img_t, ids, mask)
        probs  = F.softmax(logits, dim=1)[0]

    real_prob = probs[0].item()
    fake_prob = probs[1].item()
    label     = "🟢 REAL" if real_prob > fake_prob else "🔴 FAKE"
    conf      = max(real_prob, fake_prob) * 100

    result  = f"{label}  ({conf:.1f}% confidence)"
    details = f"Real: {real_prob*100:.1f}%  |  Fake: {fake_prob*100:.1f}%"
    note    = "⚠️ Note: Model trained on Reddit-style content. May be less accurate on professional news sources."

    return result, details, note

# ─────────────────────────────────────────────────────────────────────────────
# 4. GRADIO INTERFACE
# ─────────────────────────────────────────────────────────────────────────────

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(label="Upload News Image"),
        gr.Textbox(label="News Headline", placeholder="Enter the news headline here...")
    ],
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Confidence Breakdown"),
        gr.Textbox(label="Note")
    ],
    title="📰 Multimodal Fake News Detector",
    description="""
    Upload a news image and enter its headline. The model jointly analyzes both modalities
    using a **ViT + BERT + Cross-Attention** architecture to predict whether the news is real or fake.

    **Note:** This model detects image-text inconsistencies. It may not catch cases where
    both image and text are fabricated but mutually consistent (coordinated misinformation).
    """,
    examples=[],
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch()
