import torch
from PIL import Image
import requests
from io import BytesIO


# --- Option 1: Using Pre-trained BLIP (Easiest, Ready to Run) ---
def run_blip_captioning(image_path_or_url):
    """
    Generate captions using Microsoft's BLIP model.
    Works offline after first download of weights.
    """
    print("Loading BLIP model (first time may take a few minutes)...")

    from transformers import BlipProcessor, BlipForConditionalGeneration

    # Load processor and model
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    # Load image
    try:
        if image_path_or_url.startswith("http"):
            response = requests.get(image_path_or_url)
            img = Image.open(BytesIO(response.content)).convert("RGB")
        else:
            img = Image.open(image_path_or_url).convert("RGB")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # Process and generate caption
    inputs = processor(img, return_tensors="pt")
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)

    print(f"📝 Generated Caption: {caption}")
    return caption


# --- Option 2: Custom CNN-LSTM Architecture (Training Skeleton) ---
# Uncomment and adapt this if you want to train from scratch on datasets like Flickr8k

"""
import torch
import torch.nn as nn
import torchvision.models as models

class CNNEncoder(nn.Module):
    def __init__(self, embed_size):
        super(CNNEncoder, self).__init__()
        resnet = models.resnet152(pretrained=True)
        modules = list(resnet.children())[:-1]  # Remove last FC layer
        self.resnet = nn.Sequential(*modules)
        self.linear = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)

    def forward(self, images):
        with torch.no_grad():
            features = self.resnet(images)  # (batch, 2048, 1, 1)
        features = features.reshape(features.size(0), -1)
        features = self.bn(self.linear(features))
        return features

class LSTMDecoder(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super(LSTMDecoder, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(0.5)

    def forward(self, features, captions):
        embeddings = self.dropout(self.embed(captions[:, :-1]))
        embeddings = torch.cat((features.unsqueeze(1), embeddings), dim=1)
        lstm_out, _ = self.lstm(embeddings)
        outputs = self.linear(lstm_out)
        return outputs

# Training loop would require: dataset loader, loss function (CrossEntropy), 
# and teacher forcing. This is the standard architecture.
"""

# --- Main Execution ---
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("🖼️ Image Captioning AI")
    print("=" * 50 + "\n")

    # Example: Use a sample image URL or local path
    # You can change this to any image URL or local file path
    test_image = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"

    # For local image: test_image = "path/to/your/image.jpg"

    print(f"Generating caption for: {test_image}")
    run_blip_captioning(test_image)