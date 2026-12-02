
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

# Step 1: Page title and layout
st.set_page_config(
    page_title="ResNet18 Image Classifier",
    page_icon="🖼️",
    layout="centered",
)

# Step 3: Force CPU-only execution

DEVICE = torch.device("cpu")
torch.set_num_threads(2)  # keeps the app light on free hosting tiers



# Step 4: Load pre-trained ResNet18 and set evaluation mode

@st.cache_resource(show_spinner="Loading pre-trained ResNet18 ...")
def load_model():
    weights = models.ResNet18_Weights.DEFAULT  # ImageNet-1k weights
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()  # disables dropout / uses running stats in batch norm
    # Step 5: recommended preprocessing bundled with these weights
    # (resize 256 -> center crop 224 -> to tensor -> normalise with ImageNet mean/std)
    preprocess = weights.transforms()
    class_names = weights.meta["categories"]
    return model, preprocess, class_names


model, preprocess, class_names = load_model()


# Step 6: User interface with image upload

st.title("🖼️ Image Classification with ResNet18")
st.write(
    "Upload a JPG or PNG image. A pre-trained **ResNet18** (ImageNet, 1000 classes) "
    "running on **CPU** will predict the top-5 classes."
)

with st.sidebar:
    st.header("About")
    st.write("**Model:** ResNet18 (torchvision)")
    st.write("**Device:** CPU only")
    st.write("**Input size:** 224 x 224 RGB")
    st.write("**Output:** 1000 ImageNet classes")
    st.write("**Parameters:** ~11.7 million")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")  # force 3 channels (handles PNG alpha / grayscale)
    st.image(image, caption=f"Uploaded image ({image.width} x {image.height} px)", use_container_width=True)


    # Step 7: Image -> tensor, inference without gradient computation

    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)  # shape: (1, 3, 224, 224)

    with torch.no_grad():
        logits = model(input_tensor)  # shape: (1, 1000), raw scores


    # Step 8: Softmax and top-5 predictions

    probabilities = F.softmax(logits, dim=1)[0]
    top5_prob, top5_idx = torch.topk(probabilities, k=5)

    results = pd.DataFrame(
        {
            "Rank": range(1, 6),
            "Class": [class_names[i] for i in top5_idx.tolist()],
            "Probability": top5_prob.tolist(),
        }
    )
    results["Probability (%)"] = (results["Probability"] * 100).round(2)

    st.subheader("Top-5 predictions")
    st.dataframe(
        results[["Rank", "Class", "Probability (%)"]],
        hide_index=True,
        use_container_width=True,
    )

    best = results.iloc[0]
    st.success(f"Best prediction: **{best['Class']}** ({best['Probability (%)']:.2f}%)")

    # -----------------------------------------------------------
    # Step 9: Bar chart of prediction probabilities
    # -----------------------------------------------------------
    st.subheader("Prediction probabilities")
    chart_df = results.set_index("Class")[["Probability (%)"]]
    st.bar_chart(chart_df)

    # Process path (supports the discussion required in Step 10)
    with st.expander("Show processing pipeline"):
        st.markdown(
            f"""
1. **Upload** -> PIL image, converted to RGB ({image.width} x {image.height})
2. **Resize** to 256 px (shorter side) and **center-crop** to 224 x 224
3. **ToTensor** -> pixel values scaled from 0-255 to 0-1, shape `(3, 224, 224)`
4. **Normalise** with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
5. **Add batch dimension** -> `{tuple(input_tensor.shape)}`
6. **Forward pass** under `torch.no_grad()` -> logits `{tuple(logits.shape)}`
7. **Softmax** -> probabilities summing to {probabilities.sum().item():.3f}
8. **Top-k (k=5)** -> ranked class names and probabilities
"""
        )
else:
    st.info("Please upload an image to start.")
