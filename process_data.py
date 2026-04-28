import pandas as pd
from textblob import TextBlob

def analyze_review_lite(text):
    blob = TextBlob(str(text))
    aspects = []
    for i in range(len(blob.tags) - 1):
        word, pos = blob.tags[i]
        next_word, next_pos = blob.tags[i+1]
        if pos.startswith('JJ') and next_pos.startswith('NN'):
            aspects.append(f"{word} {next_word}")
    return ", ".join(aspects)

df = pd.read_csv('dataset/cleaned_reviews.csv')

df_subset = df.head(5000).copy()

print("Analyzing aspects... please wait.")
df_subset['Extracted_Aspects'] = df_subset['Review Text'].apply(analyze_review_lite)

df_subset.to_csv('dataset/analyzed_sample.csv', index=False)
print("Done! Check 'analyzed_sample.csv' to see the new column.")