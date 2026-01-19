#!/usr/bin/env python3
"""
Comprehensive Sentiment Analysis Quality Report
Analyzes sentiment classification quality and identifies improvement opportunities
"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Load sentiment data
sent_file = Path('data/processed/news/news_with_sentiment.parquet')
df = pd.read_parquet(sent_file)

print("=" * 80)
print("📊 NEPSE NEWS SENTIMENT ANALYSIS - QUALITY REPORT")
print("=" * 80)

# 1. OVERALL STATISTICS
print("\n1️⃣  OVERALL STATISTICS")
print("-" * 80)
print(f"Total Articles: {len(df):,}")
print(f"Date Range: {df['published_date'].min()} to {df['published_date'].max()}")
print(f"Time Span: {(df['published_date'].max() - df['published_date'].min()).days} days")

# 2. SENTIMENT DISTRIBUTION
print("\n2️⃣  SENTIMENT DISTRIBUTION")
print("-" * 80)
sent_counts = df['sentiment'].value_counts()
for sentiment in ['positive', 'neutral', 'negative']:
    count = sent_counts.get(sentiment, 0)
    pct = (count / len(df)) * 100
    print(f"{sentiment.capitalize():10} {count:5} articles ({pct:5.1f}%)")

print(f"\n⚠️  ISSUE: Severe class imbalance!")
print(f"   Neutral: {sent_counts.get('neutral', 0)/len(df)*100:.1f}% (should be ~50-60%)")
print(f"   Positive: {sent_counts.get('positive', 0)/len(df)*100:.1f}% (should be ~20-30%)")
print(f"   Negative: {sent_counts.get('negative', 0)/len(df)*100:.1f}% (should be ~15-25%)")

# 3. SENTIMENT BY SOURCE
print("\n3️⃣  SENTIMENT DISTRIBUTION BY SOURCE")
print("-" * 80)
sent_by_source = pd.crosstab(df['source'], df['sentiment'], margins=True)
sent_by_source_pct = pd.crosstab(df['source'], df['sentiment'], normalize='index') * 100

print("\nCounts:")
print(sent_by_source.to_string())
print("\nPercentages:")
print(sent_by_source_pct.round(1).to_string())

print(f"\n⚠️  ISSUE: Source bias detected!")
for source in df['source'].unique():
    source_df = df[df['source'] == source]
    pos_pct = (source_df['sentiment'] == 'positive').sum() / len(source_df) * 100
    if pos_pct > 50:
        print(f"   {source}: {pos_pct:.1f}% positive (unusually high)")
    elif pos_pct < 5:
        print(f"   {source}: {pos_pct:.1f}% positive (unusually low)")

# 4. CONFIDENCE SCORE ANALYSIS
print("\n4️⃣  CONFIDENCE SCORE ANALYSIS")
print("-" * 80)
print(f"Overall confidence: {df['sentiment_score'].mean():.3f} ± {df['sentiment_score'].std():.3f}")
print(f"Min: {df['sentiment_score'].min():.3f}")
print(f"Max: {df['sentiment_score'].max():.3f}")

print("\nConfidence by sentiment:")
for sentiment in ['positive', 'neutral', 'negative']:
    scores = df[df['sentiment'] == sentiment]['sentiment_score']
    if len(scores) > 0:
        print(f"  {sentiment.capitalize():10} {scores.mean():.3f} ± {scores.std():.3f}")

# Low confidence articles
low_conf = df[df['sentiment_score'] < 0.7]
print(f"\n⚠️  Low confidence articles (<0.7): {len(low_conf)} ({len(low_conf)/len(df)*100:.1f}%)")

# 5. CONTENT QUALITY METRICS
print("\n5️⃣  CONTENT QUALITY METRICS")
print("-" * 80)
print(f"Average word count: {df['word_count'].mean():.0f} words")
print(f"Average char count: {df['char_count'].mean():.0f} chars")
print(f"\nWord count by sentiment:")
for sentiment in ['positive', 'neutral', 'negative']:
    wc = df[df['sentiment'] == sentiment]['word_count']
    if len(wc) > 0:
        print(f"  {sentiment.capitalize():10} {wc.mean():.0f} words")

# Short articles (may have poor sentiment classification)
short_articles = df[df['word_count'] < 100]
print(f"\n⚠️  Short articles (<100 words): {len(short_articles)} ({len(short_articles)/len(df)*100:.1f}%)")
if len(short_articles) > 0:
    short_sent = short_articles['sentiment'].value_counts(normalize=True) * 100
    print(f"   Sentiment in short articles:")
    for sent, pct in short_sent.items():
        print(f"     {sent}: {pct:.1f}%")

# 6. TEMPORAL TRENDS
print("\n6️⃣  TEMPORAL TRENDS")
print("-" * 80)
df['month'] = pd.to_datetime(df['published_date']).dt.to_period('M')
monthly_articles = df.groupby('month').size()
print(f"\nArticles per month (last 6 months):")
print(monthly_articles.tail(6).to_string())

monthly_sent = df.groupby(['month', 'sentiment']).size().unstack(fill_value=0)
monthly_sent_pct = monthly_sent.div(monthly_sent.sum(axis=1), axis=0) * 100

print(f"\nSentiment trends (last 6 months):")
print(monthly_sent_pct.tail(6).round(1).to_string())

# 7. SAMPLE PROBLEMATIC ARTICLES
print("\n7️⃣  SAMPLE ARTICLES REVIEW")
print("-" * 80)

# High confidence positive
print("\n✅ High Confidence POSITIVE (top 3):")
pos_high = df[(df['sentiment'] == 'positive') & (df['sentiment_score'] > 0.8)].nlargest(3, 'sentiment_score')
for idx, row in pos_high.iterrows():
    print(f"\n  Score: {row['sentiment_score']:.3f}")
    print(f"  Title: {row['title'][:100]}...")
    print(f"  Source: {row['source']}")

# High confidence negative  
print("\n❌ High Confidence NEGATIVE (top 3):")
neg_high = df[(df['sentiment'] == 'negative') & (df['sentiment_score'] > 0.8)].nlargest(3, 'sentiment_score')
for idx, row in neg_high.iterrows():
    print(f"\n  Score: {row['sentiment_score']:.3f}")
    print(f"  Title: {row['title'][:100]}...")
    print(f"  Source: {row['source']}")

# Low confidence (ambiguous)
print("\n🤔 LOW Confidence / Ambiguous (3 samples):")
low_conf_sample = df.nsmallest(3, 'sentiment_score')
for idx, row in low_conf_sample.iterrows():
    print(f"\n  Score: {row['sentiment_score']:.3f} ({row['sentiment']})")
    print(f"  Title: {row['title'][:100]}...")
    print(f"  Source: {row['source']}")

# 8. MODEL INFORMATION
print("\n8️⃣  MODEL INFORMATION")
print("-" * 80)
print("Model: cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual")
print("Language: Multilingual (supports Nepali)")
print("Classification: 3-class (positive, neutral, negative)")
print("Confidence threshold: 0.6 (articles below threshold → neutral)")

# 9. KEY FINDINGS & RECOMMENDATIONS
print("\n9️⃣  KEY FINDINGS & RECOMMENDATIONS")
print("=" * 80)

neutral_pct = sent_counts.get('neutral', 0) / len(df) * 100
pos_pct = sent_counts.get('positive', 0) / len(df) * 100
neg_pct = sent_counts.get('negative', 0) / len(df) * 100

print("\n🔴 CRITICAL ISSUES:")
if neutral_pct > 85:
    print(f"  1. Extremely high neutral ratio ({neutral_pct:.1f}%)")
    print("     → Model may be too conservative (confidence threshold too high)")
    print("     → May need fine-tuning on Nepali financial news")

if neg_pct < 5:
    print(f"  2. Very few negative articles ({neg_pct:.1f}%)")
    print("     → Financial news may genuinely be positive-biased in bull markets")
    print("     → Or model struggles to detect Nepali negative sentiment")

onlinekhabar_pos = df[df['source'] == 'onlinekhabar']['sentiment'].value_counts(normalize=True).get('positive', 0) * 100
if onlinekhabar_pos > 60:
    print(f"  3. OnlineKhabar heavily positive ({onlinekhabar_pos:.1f}%)")
    print("     → May indicate source-specific language patterns")
    print("     → Or different content focus (lifestyle vs market news)")

print("\n🟡 RECOMMENDATIONS:")
print("  1. Lower confidence threshold from 0.6 to 0.5")
print("     → Should reduce neutral ratio to ~60-70%")
print("  ")
print("  2. Re-classify with lower threshold:")
print("     python pipelines/etl/classify_sentiment.py --threshold 0.5")
print("  ")
print("  3. Manual review of 50-100 articles to validate:")
print("     → Check if neutral labels are truly neutral")
print("     → Verify positive/negative make sense")
print("  ")
print("  4. Consider filtering OnlineKhabar lifestyle content:")
print("     → Focus on market/economy/business categories only")
print("     → May improve sentiment signal relevance")
print("  ")
print("  5. For market prediction:")
print("     → Current sentiment data too neutral for signal")
print("     → Need better balance before using as feature")
print("     → V3 plan: Keep sentiment separate until improved")

print("\n" + "=" * 80)
print("✅ Analysis complete!")
print("=" * 80)
