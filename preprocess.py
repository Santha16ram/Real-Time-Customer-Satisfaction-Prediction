import pandas as pd
import re

def clean_text(text): 
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove HTML but keep punctuation that helps split sentences
    text = re.sub(r'<.*?>', '', text)
    # Expand common negations so the model recognizes "not"
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'s", " is", text)
    # Keep letters, numbers, and basic punctuation (.,!)
    # Crucially, we do NOT remove 'but' here
    text = re.sub(r"[^a-zA-Z0-9.!, ]", "", text)
    return " ".join(text.split())

# Assuming reviews.csv is in your dataset folder
df = pd.read_csv('dataset/reviews.csv')
df = df.dropna(subset=['Review Text'])
df['Review Text'] = df['Review Text'].apply(clean_text)

# We keep 'Recommended IND' as our target (1 = Positive, 0 = Negative)
df.to_csv('dataset/cleaned_reviews.csv', index=False)
print("Preprocessing complete. 'but' and negations preserved.")