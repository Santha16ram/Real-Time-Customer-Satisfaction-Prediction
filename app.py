from flask import Flask, render_template, request, jsonify
import pandas as pd
import requests
import json
import joblib
import re
import os
import io
import base64
import time
import random
from collections import Counter
from bs4 import BeautifulSoup
from preprocess import preprocess_for_model, preprocess_for_lexicon
# --- MATPLOTLIB NON-GUI BACKEND ---
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

app = Flask(__name__)

# ══════════════════════════════════════════════
#  LEXICON-BASED POLARITY (replaces TextBlob)
#  Same weighted-ensemble math, no extra dep
# ══════════════════════════════════════════════
POSITIVE_WORDS = {
    'excellent','amazing','love','perfect','great','beautiful','wonderful','fantastic',
    'awesome','outstanding','brilliant','superb','nice','good','happy','pleased',
    'comfortable','soft','quality','elegant','stylish','recommend','worth',
    'flattering','gorgeous','stunning','lovely','best','favorite','pleased',
    'fits','looks','smooth','lightweight','breathable','durable','sturdy',
    'satisfied','impressed','thrilled','delighted','enjoy','enjoying'
}
NEGATIVE_WORDS = {
    'terrible','awful','horrible','worst','bad','poor','cheap','flimsy','itchy',
    'rough','stiff','uncomfortable','disappointed','disappointing','waste',
    'return','returned','ripped','broken','broke','torn','hole','disaster',
    'unwearable','scratchy','tight','small','large','loose','weird','strange',
    'ugly','hate','hated','regret','never','avoid','overpriced','misleading',
    'shrink','shrank','faded','wrong','defective','damaged','fell','apart'
}
NEGATORS = {'not','no','never','neither','nor','barely','hardly','scarcely'}
INTENSIFIERS = {'very','extremely','really','so','super','absolutely','totally','quite'}

def lexicon_polarity(text: str) -> float:
    """Returns polarity in [-1, 1] — same concept as TextBlob.sentiment.polarity"""
    text = preprocess_for_lexicon(text)        # stem before lexicon scan
    tokens = re.findall(r"\b\w+\b", text)
    score, count = 0.0, 0
    i = 0
    while i < len(tokens):
        t = tokens[i]
        window = tokens[max(0, i-2):i]
        negated = any(w in NEGATORS for w in window)
        intensified = any(w in INTENSIFIERS for w in window)
        multiplier = 1.4 if intensified else 1.0
        if negated:
            multiplier *= -1
        if t in POSITIVE_WORDS:
            score += 1.0 * multiplier
            count += 1
        elif t in NEGATIVE_WORDS:
            score -= 1.0 * multiplier
            count += 1
        i += 1
    if count == 0:
        return 0.0
    return max(-1.0, min(1.0, score / count))

# ══════════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════════
MODEL_PATH = 'models/nb_sentiment_model.pkl'
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    print("Warning: nb_sentiment_model.pkl not found!")

# ══════════════════════════════════════════════
#  LOAD DATASET
# ══════════════════════════════════════════════
try:
    df = pd.read_csv('dataset/analyzed_sample.csv')
except FileNotFoundError:
    df = pd.DataFrame()

# ══════════════════════════════════════════════
#  1. CORE ENSEMBLE LOGIC (NB + Lexicon, 50/50)
#     Hard-override tiers preserved from original
# ══════════════════════════════════════════════
def get_ensemble_score(text: str) -> float:
    if not text or model is None:
        return 0.5

    clean = preprocess_for_model(text)

    nb_probs = model.predict_proba([text])[0]
    nb_score = nb_probs[1]

    tb_polarity = lexicon_polarity(text)
    tb_score = (tb_polarity + 1) / 2

    text_clean = text.lower()

    # Tier 1 – Total Failure
    failures = ['ripped','broke','torn','hole','terrible','worst','waste',
                'disaster','unwearable']
    if any(w in text_clean for w in failures):
        return 0.35

    # Tier 2 – Comfort / Fit critics
    critics = ['itchy','small','cheap','rough','return','disappointed',
               'poor','stiff','scratchy']
    neg_comfort = ['not comfortable','not the most comfortable','uncomfortable']
    if any(w in text_clean for w in critics) or any(p in text_clean for p in neg_comfort):
        return min(nb_score, tb_score, 0.50)

    # Normal weighted ensemble
    return (nb_score * 0.5) + (tb_score * 0.5)


def analyze_weighted_sentiment(text: str) -> float:
    """80/20 recency-bias split on 'but'/'however'"""
    text_lower = text.lower()
    if 'but' in text_lower or 'however' in text_lower:
        parts = re.split(r'\bbut\b|\bhowever\b', text_lower, maxsplit=1)
        if len(parts) > 1:
            s1 = get_ensemble_score(parts[0])
            s2 = get_ensemble_score(parts[1])
            return (s1 * 0.2) + (s2 * 0.8)
    return get_ensemble_score(text)


def score_to_label(score: float):
    if score > 0.62:
        return "SUCCESSFUL", "success"
    elif score >= 0.48:
        return "NEUTRAL", "needs slight improvement"
    else:
        return "UNSUCCESSFUL", "requires proper addressal"

# ══════════════════════════════════════════════
#  2. ASPECT EXTRACTION
# ══════════════════════════════════════════════
# Minimal POS tagger using known suffix rules (no NLTK needed)
def simple_pos_tag(tokens):
    tagged = []
    adj_suffixes = ('ful','ous','ish','ive','ic','al','ent','ant','able','ible',
                    'less','ary','ory','ory','ed','ing','er','est')
    noun_suffixes = ('tion','sion','ness','ment','ity','ty','ance','ence',
                     'ship','age','ure','th','dom','ism','ist','er','or')
    for t in tokens:
        if t.endswith(adj_suffixes) or t in POSITIVE_WORDS | NEGATIVE_WORDS:
            tagged.append((t, 'JJ'))
        elif t.endswith(noun_suffixes):
            tagged.append((t, 'NN'))
        else:
            tagged.append((t, 'NN'))
    return tagged


def analyze_aspects(text: str) -> str:
    segments = re.split(r'\bbut\b|\bhowever\b', text.lower())
    all_aspects = []
    for seg in segments:
        words = re.findall(r'\b[a-z]+\b', seg.strip())
        tags = simple_pos_tag(words)
        for i in range(len(tags) - 1):
            word, pos = tags[i]
            next_word, next_pos = tags[i + 1]
            if pos.startswith('JJ') and next_pos.startswith('NN'):
                prefix = ""
                if i > 0 and tags[i-1][0] in ['not','no','never','very']:
                    prefix = tags[i-1][0] + " "
                all_aspects.append(f"{prefix}{word} {next_word}")
    if not all_aspects:
        # fallback: extract notable adjectives/nouns
        fb = [w for w in re.findall(r'\b[a-z]+\b', text.lower())
              if w in POSITIVE_WORDS or w in NEGATIVE_WORDS]
        return " | ".join(fb[:6]) if fb else "No specific aspects detected"
    return " | ".join(dict.fromkeys(all_aspects))  # deduplicate order-preserving

# ══════════════════════════════════════════════
#  3. SCRAPER
#     Multi-strategy: requests + BeautifulSoup
#     Tries multiple review selectors
# ══════════════════════════════════════════════
HEADERS_LIST = [
    {
        'User-Agent': 'Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) '
                      'AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    },
    {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                      'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
        'Accept-Language': 'en-US,en;q=0.9',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Referer': 'https://www.google.com/',
    },
]

# CSS selectors known to work on popular review sites
REVIEW_SELECTORS = [
    # Generic
    '[data-hook="review-body"]',           # Amazon
    '.review-text-content span',           # Amazon alt
    '.a-size-base.review-text',
    '[class*="ReviewBody"]',
    '[class*="review-body"]',
    '[class*="review_body"]',
    '[class*="review-content"]',
    '[class*="reviewText"]',
    '[class*="review-text"]',
    '[itemprop="reviewBody"]',
    '.yotpo-review-wrapper .content-review',  # Yotpo
    '.review__body',
    '.review-content p',
    '.stamped-review-content',
    'section.review p',
    'article p',
]

def extract_reviews_from_html(html: str) -> list:
    soup = BeautifulSoup(html, 'html.parser')
    reviews = []

    # Try targeted selectors first
    for sel in REVIEW_SELECTORS:
        elements = soup.select(sel)
        if elements:
            for el in elements:
                t = el.get_text(separator=' ', strip=True)
                if 40 < len(t) < 2000:
                    reviews.append(t)
            if len(reviews) >= 3:
                break

    # Fallback: all <p> tags with enough length
    if len(reviews) < 3:
        for p in soup.find_all('p'):
            t = p.get_text(strip=True)
            if 50 < len(t) < 1500:
                reviews.append(t)

    # Deduplicate preserving order
    seen, out = set(), []
    for r in reviews:
        key = r[:80]
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out[:40]  # cap at 40 reviews


def scrape_url(url: str) -> dict:
    """Returns {'reviews': [...], 'error': str|None, 'method': str}"""
    for i, headers in enumerate(HEADERS_LIST):
        try:
            time.sleep(random.uniform(0.3, 0.8))
            resp = requests.get(url, headers=headers, timeout=18,
                                allow_redirects=True)
            if resp.status_code == 200:
                reviews = extract_reviews_from_html(resp.text)
                if reviews:
                    return {'reviews': reviews, 'error': None,
                            'method': f'HTTP strategy {i+1}'}
        except requests.exceptions.ConnectionError:
            return {'reviews': [], 'error': 'Network unavailable — server cannot reach the internet. Use Manual Paste instead.', 'method': None}
        except Exception as e:
            continue

    # Try a simple JSON/structured-data pass
    try:
        resp = requests.get(url, headers=HEADERS_LIST[0], timeout=12)
        soup = BeautifulSoup(resp.text, 'html.parser')
        for script in soup.find_all('script', type='application/ld+json'):
            try:
                data = json.loads(script.string or '')
                reviews = []
                items = data if isinstance(data, list) else [data]
                for item in items:
                    if item.get('@type') in ('Review', 'UserReview'):
                        body = item.get('reviewBody', '') or item.get('description', '')
                        if len(body) > 30:
                            reviews.append(body)
                    elif item.get('@type') == 'Product':
                        for rv in item.get('review', []):
                            body = rv.get('reviewBody', '')
                            if len(body) > 30:
                                reviews.append(body)
                if reviews:
                    return {'reviews': reviews[:30], 'error': None, 'method': 'JSON-LD'}
            except Exception:
                pass
    except Exception:
        pass

    return {
        'reviews': [],
        'error': 'No reviews extracted. The site may block scrapers — try Manual Paste.',
        'method': None
    }

# ══════════════════════════════════════════════
#  4. CHART GENERATION
# ══════════════════════════════════════════════
CHART_STYLE = {
    'bg': '#ffffff',
    'card': '#f9fafb',
    'text': '#111827',
    'sub': '#6b7280',
    'gold': '#b8902a',
    'teal': '#0a7a70',
    'rose': '#c03030',
    'blue': '#3b5bdb',
    'purple': '#7c3aed',
    'border': '#e5e7eb',
    'grid': '#f3f4f6',
}

def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode('utf8')
    plt.close(fig)
    return b64


def make_dashboard_charts(filtered_df: pd.DataFrame) -> dict:
    cs = CHART_STYLE
    charts = {}

    # ── Chart 1: Rating Distribution (horizontal bar) ──
    fig, ax = plt.subplots(figsize=(5.5, 3.2), facecolor=cs['bg'])
    ax.set_facecolor(cs['bg'])
    counts = filtered_df['Rating'].value_counts().sort_index()
    stars = [f"{'★'*i}" for i in counts.index]
    colors = [cs['rose'], cs['rose'], cs['sub'], cs['teal'], cs['gold']]
    bars = ax.barh(stars, counts.values, color=colors[:len(stars)],
                   height=0.6, edgecolor='none')
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_width() + max(counts.values)*0.01, bar.get_y() + bar.get_height()/2,
                str(val), va='center', fontsize=8, color=cs['text'], fontweight='600')
    ax.set_xlabel('Reviews', fontsize=8, color=cs['sub'])
    ax.set_title('Rating Distribution', fontsize=10, fontweight='700',
                 color=cs['text'], pad=10)
    ax.tick_params(colors=cs['text'], labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(cs['border'])
    ax.spines['bottom'].set_color(cs['border'])
    ax.set_xlim(0, max(counts.values) * 1.18)
    ax.xaxis.grid(True, color=cs['grid'], linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.2)
    charts['rating_dist'] = fig_to_b64(fig)

    # ── Chart 2: Recommend Donut ──
    fig, ax = plt.subplots(figsize=(4.0, 3.2), facecolor=cs['bg'])
    ax.set_facecolor(cs['bg'])
    rec = filtered_df['Recommended IND'].value_counts()
    vals = [rec.get(1, 0), rec.get(0, 0)]
    wedge_colors = [cs['teal'], cs['rose']]
    wedges, texts, autotexts = ax.pie(
        vals, labels=['Recommended', 'Not'], autopct='%1.1f%%',
        colors=wedge_colors, startangle=90,
        wedgeprops={'edgecolor': cs['bg'], 'linewidth': 2.5},
        pctdistance=0.75
    )
    for t in texts:
        t.set_fontsize(8); t.set_color(cs['text']); t.set_fontweight('600')
    for at in autotexts:
        at.set_fontsize(8); at.set_color('#fff'); at.set_fontweight('700')
    centre = plt.Circle((0, 0), 0.52, color=cs['bg'])
    ax.add_patch(centre)
    ax.set_title('Recommendation Split', fontsize=10, fontweight='700',
                 color=cs['text'], pad=8)
    fig.tight_layout(pad=1.0)
    charts['recommend_donut'] = fig_to_b64(fig)

    # ── Chart 3: Category Breakdown ──
    fig, ax = plt.subplots(figsize=(5.5, 3.4), facecolor=cs['bg'])
    ax.set_facecolor(cs['bg'])
    cat_counts = filtered_df['Class Name'].value_counts().head(8)
    palette = [cs['gold'], cs['teal'], cs['blue'], cs['purple'],
               cs['rose'], '#f59e0b', '#10b981', '#6366f1']
    bars = ax.bar(cat_counts.index, cat_counts.values,
                  color=palette[:len(cat_counts)], edgecolor='none', width=0.6)
    for bar, val in zip(bars, cat_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(cat_counts.values)*0.01,
                str(val), ha='center', fontsize=7.5, color=cs['text'], fontweight='600')
    ax.set_title('Top Categories', fontsize=10, fontweight='700',
                 color=cs['text'], pad=10)
    ax.tick_params(axis='x', labelsize=7, rotation=30, colors=cs['text'])
    ax.tick_params(axis='y', labelsize=7.5, colors=cs['sub'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(cs['border'])
    ax.spines['bottom'].set_color(cs['border'])
    ax.yaxis.grid(True, color=cs['grid'], linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.2)
    charts['category_bar'] = fig_to_b64(fig)

    # ── Chart 4: Avg Rating per Department ──
    fig, ax = plt.subplots(figsize=(5.0, 3.0), facecolor=cs['bg'])
    ax.set_facecolor(cs['bg'])
    dept_avg = filtered_df.groupby('Department Name')['Rating'].mean().sort_values(ascending=False)
    bar_colors = [cs['teal'] if v >= 4.0 else cs['gold'] if v >= 3.5 else cs['rose']
                  for v in dept_avg.values]
    bars = ax.barh(dept_avg.index, dept_avg.values, color=bar_colors,
                   height=0.55, edgecolor='none')
    for bar, val in zip(bars, dept_avg.values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}★', va='center', fontsize=8, color=cs['text'], fontweight='600')
    ax.set_xlim(0, 5.6)
    ax.axvline(x=3.5, color=cs['border'], linewidth=1, linestyle='--', alpha=0.8)
    ax.set_title('Avg Rating by Department', fontsize=10, fontweight='700',
                 color=cs['text'], pad=10)
    ax.tick_params(colors=cs['text'], labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(cs['border'])
    ax.spines['bottom'].set_color(cs['border'])
    ax.xaxis.grid(True, color=cs['grid'], linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.2)
    charts['dept_avg'] = fig_to_b64(fig)

    return charts


def make_analysis_chart(reviews: list, scores: list) -> str:
    """Sentiment distribution chart for a batch of analyzed reviews."""
    cs = CHART_STYLE
    labels = [score_to_label(s)[0] for s in scores]
    cnt = Counter(labels)
    cats = ['SUCCESSFUL', 'NEUTRAL', 'UNSUCCESSFUL']
    vals = [cnt.get(c, 0) for c in cats]
    colors = [cs['teal'], cs['gold'], cs['rose']]

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), facecolor=cs['bg'])

    # Left: bar chart
    ax = axes[0]
    ax.set_facecolor(cs['bg'])
    bars = ax.bar(cats, vals, color=colors, edgecolor='none', width=0.5)
    for bar, val in zip(bars, vals):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(val), ha='center', fontsize=9, color=cs['text'], fontweight='700')
    ax.set_title('Sentiment Breakdown', fontsize=9.5, fontweight='700', color=cs['text'])
    ax.tick_params(axis='x', labelsize=8, colors=cs['text'])
    ax.tick_params(axis='y', labelsize=7.5, colors=cs['sub'])
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(cs['border']); ax.spines['bottom'].set_color(cs['border'])
    ax.yaxis.grid(True, color=cs['grid'], linewidth=0.5); ax.set_axisbelow(True)

    # Right: score distribution histogram
    ax2 = axes[1]
    ax2.set_facecolor(cs['bg'])
    ax2.hist(scores, bins=12, color=cs['blue'], edgecolor=cs['bg'], alpha=0.85)
    ax2.axvline(x=0.62, color=cs['teal'], linewidth=1.5, linestyle='--', alpha=0.8)
    ax2.axvline(x=0.48, color=cs['rose'], linewidth=1.5, linestyle='--', alpha=0.8)
    ax2.set_title('Score Distribution', fontsize=9.5, fontweight='700', color=cs['text'])
    ax2.set_xlabel('Ensemble Score', fontsize=8, color=cs['sub'])
    ax2.tick_params(colors=cs['text'], labelsize=7.5)
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_color(cs['border']); ax2.spines['bottom'].set_color(cs['border'])
    ax2.yaxis.grid(True, color=cs['grid'], linewidth=0.5); ax2.set_axisbelow(True)

    fig.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ══════════════════════════════════════════════
#  5. ROUTE
# ══════════════════════════════════════════════
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_data = None
    url_result = None
    analysis_chart = None
    scraped_reviews_display = []
    search_query = request.args.get('search', '').lower()
    page = int(request.args.get('page', 1))
    per_page = 20

    if request.method == 'POST':
        user_input    = request.form.get('review_text', '').strip()
        product_url   = request.form.get('product_url', '').strip()
        manual_reviews = request.form.get('manual_reviews', '').strip()

        # ── Individual review analysis ──
        if user_input:
            score = analyze_weighted_sentiment(user_input)
            label, cls = score_to_label(score)
            aspects = analyze_aspects(user_input)
            prediction_data = {
                'score': round(score * 100, 1),
                'label': label,
                'cls': cls,
                'aspects': aspects,
            }

        # ── Batch analysis (URL or manual) ──
        reviews_to_analyze = []
        scrape_error = None

        if product_url:
            result = scrape_url(product_url)
            reviews_to_analyze = result['reviews']
            scrape_error = result['error']
        elif manual_reviews:
            reviews_to_analyze = [r.strip() for r in manual_reviews.split('\n') if len(r.strip()) > 10]

        if reviews_to_analyze:
            scores = [analyze_weighted_sentiment(r) for r in reviews_to_analyze]
            avg_score = sum(scores) / len(scores)
            label, cls = score_to_label(avg_score)

            # Summary insight
            pos_pct = round(sum(1 for s in scores if s > 0.62) / len(scores) * 100)
            neu_pct = round(sum(1 for s in scores if 0.48 <= s <= 0.62) / len(scores) * 100)
            neg_pct = 100 - pos_pct - neu_pct

            if label == 'SUCCESSFUL':
                summary = f"{pos_pct}% positive sentiment. Strong product-market fit."
            elif label == 'NEUTRAL':
                summary = f"Mixed reviews — {pos_pct}% positive, {neg_pct}% negative. Room for improvement."
            else:
                summary = f"{neg_pct}% negative sentiment. Significant issues need addressing."

            # Per-review breakdown (top 8 for display)
            scraped_reviews_display = []
            for rv, sc in zip(reviews_to_analyze[:8], scores[:8]):
                lbl, c = score_to_label(sc)
                scraped_reviews_display.append({
                    'text': rv[:220] + ('…' if len(rv) > 220 else ''),
                    'score': round(sc * 100, 1),
                    'label': lbl,
                    'cls': c,
                })

            url_result = {
                'status': label,
                'score': round(avg_score * 100, 1),
                'count': len(reviews_to_analyze),
                'summary': summary,
                'cls': cls,
                'pos_pct': pos_pct,
                'neu_pct': neu_pct,
                'neg_pct': neg_pct,
            }
            analysis_chart = make_analysis_chart(reviews_to_analyze, scores)

        elif product_url or manual_reviews:
            url_result = {
                'status': 'ERROR',
                'message': scrape_error or 'No usable review text found.',
                'cls': 'danger'
            }

    # ── Dataset stats & charts ──
    total_reviews = avg_rating = 0
    top_category = 'N/A'
    table_data = []
    dashboard_charts = {}

    if not df.empty:
        filtered_df = df[df['Class Name'].str.lower().str.contains(search_query, na=False)] \
            if search_query else df.copy()

        if not filtered_df.empty:
            total_reviews = len(filtered_df)
            avg_rating = round(filtered_df['Rating'].mean(), 1)
            top_category = filtered_df['Class Name'].mode()[0]

            # Pagination
            total_pages = max(1, (total_reviews + per_page - 1) // per_page)
            page = max(1, min(page, total_pages))
            start = (page - 1) * per_page
            table_data = filtered_df.iloc[start:start + per_page].to_dict(orient='records')

            dashboard_charts = make_dashboard_charts(filtered_df)
        else:
            total_pages = 1
    else:
        total_pages = 1

    return render_template(
        'index.html',
        table_data=table_data,
        prediction_data=prediction_data,
        url_result=url_result,
        analysis_chart=analysis_chart,
        scraped_reviews_display=scraped_reviews_display,
        total_reviews=total_reviews,
        avg_rating=avg_rating,
        top_category=top_category,
        dashboard_charts=dashboard_charts,
        search_query=search_query,
        page=page,
        total_pages=total_pages,
    )


if __name__ == '__main__':
    app.run(debug=True)
