#!/usr/bin/env python3
"""
Filter news articles to keep only market-relevant content
Removes lifestyle, health, beauty, sports, and general news articles
"""
import pandas as pd
from pathlib import Path
from datetime import datetime

def is_market_relevant(row):
    """
    Determine if an article is market-relevant based on:
    1. Title keywords
    2. URL patterns
    3. Category
    4. Content keywords
    """
    # Market-related keywords (Nepali and English)
    market_keywords = [
        # Nepali
        'शेयर', 'बैंक', 'बजार', 'नेप्से', 'अर्थ', 'व्यापार', 'उद्योग', 
        'कम्पनी', 'निक्षेप', 'ऋण', 'ब्याज', 'नाफा', 'राजश्व', 'लगानी',
        'कर्जा', 'विश्व बैंक', 'राष्ट्र बैंक', 'वित्त', 'अर्थतन्त्र',
        'शेयरधनी', 'बीमा', 'पूँजी', 'सम्पत्ति', 'सूचकांक',
        # English
        'share', 'bank', 'market', 'economy', 'business', 'finance', 'stock',
        'investment', 'profit', 'revenue', 'company', 'industry', 'nepse',
        'investor', 'insurance', 'capital', 'asset', 'index', 'trading',
        'financial', 'economic', 'credit', 'loan', 'interest', 'nrb'
    ]
    
    # Lifestyle/non-market keywords to EXCLUDE
    exclude_keywords = [
        # Nepali
        'स्वास्थ्य', 'सौन्दर्य', 'मोटोपन', 'व्यायाम', 'योग', 'खेल', 'क्रिकेट',
        'पर्व', 'जितिया', 'शिक्षा', 'पढाइ', 'सिनेमा', 'गीत', 'नाच',
        'सम्बन्ध', 'प्रेम', 'विवाह', 'घर', 'भाडा', 'बिक्री',
        # English  
        'health', 'beauty', 'fitness', 'exercise', 'yoga', 'sport', 'cricket',
        'festival', 'education', 'movie', 'song', 'dance', 'love', 'marriage',
        'house for', 'apartment', 'duplex', 'bungalow', 'rent', 'bhk'
    ]
    
    title = str(row.get('title', '')).lower()
    url = str(row.get('url', '')).lower()
    content = str(row.get('content', ''))[:500].lower()  # First 500 chars
    
    # Check if has exclude keywords (immediate disqualification)
    if any(kw in title for kw in exclude_keywords):
        return False
    
    if any(kw in url for kw in exclude_keywords):
        return False
        
    # Check URL patterns that indicate non-market content
    non_market_urls = [
        'nepalbeauty', 'lifestyle', 'sports', 'cricket', 'nepalhomes.com',
        '/interview/', '/trend/', 'english.onlinekhabar.com',
        'content/desh-samachar',  # Domestic news
        'content/international',   # International news (unless economics)
        'content/nepalbeauty'
    ]
    
    if any(pattern in url for pattern in non_market_urls):
        return False
    
    # For OnlineKhabar, be more strict - must have market keywords
    if row.get('source') == 'onlinekhabar':
        has_market_kw = any(kw in title or kw in content for kw in market_keywords)
        return has_market_kw
    
    # For other sources, check market keywords
    has_market_kw = any(kw in title or kw in content for kw in market_keywords)
    
    # If title or content has market keywords, keep it
    if has_market_kw:
        return True
    
    # For sources like ShareSansar, keep all (market-focused portal)
    if row.get('source') in ['sharesansar', 'sharesansar_news']:
        return True
    
    # Default: exclude if no clear market signal
    return False


def main():
    """Filter news data to keep only market-relevant articles"""
    
    print("=" * 80)
    print("🔍 FILTERING NEWS: Keep Market-Relevant Content Only")
    print("=" * 80)
    
    # Load current sentiment data
    input_file = Path('data/processed/news/news_with_sentiment.parquet')
    output_file = Path('data/processed/news/news_with_sentiment_market_only.parquet')
    backup_file = Path('data/processed/news/news_with_sentiment_unfiltered_backup.parquet')
    
    if not input_file.exists():
        print(f"\n❌ File not found: {input_file}")
        return
    
    print(f"\n📂 Loading: {input_file}")
    df_original = pd.read_parquet(input_file)
    print(f"   Original articles: {len(df_original):,}")
    
    # Backup original
    print(f"\n💾 Creating backup: {backup_file}")
    df_original.to_parquet(backup_file, index=False)
    print(f"   ✓ Backup saved")
    
    # Apply filter
    print(f"\n🔍 Applying market-relevance filter...")
    df_original['is_market_relevant'] = df_original.apply(is_market_relevant, axis=1)
    
    df_filtered = df_original[df_original['is_market_relevant']].copy()
    df_excluded = df_original[~df_original['is_market_relevant']].copy()
    
    print(f"\n📊 FILTERING RESULTS:")
    print(f"   Kept (market-relevant): {len(df_filtered):,} articles ({len(df_filtered)/len(df_original)*100:.1f}%)")
    print(f"   Excluded (lifestyle/other): {len(df_excluded):,} articles ({len(df_excluded)/len(df_original)*100:.1f}%)")
    
    # Breakdown by source
    print(f"\n📰 BY SOURCE:")
    for source in df_original['source'].dropna().unique():
        source_name = str(source)
        orig = len(df_original[df_original['source'] == source])
        kept = len(df_filtered[df_filtered['source'] == source])
        excl = len(df_excluded[df_excluded['source'] == source])
        pct = (kept/orig*100) if orig > 0 else 0
        print(f"   {source_name:15} Orig: {orig:4} | Kept: {kept:4} ({pct:5.1f}%) | Excluded: {excl:4}")
    
    # Handle None/NaN sources
    orig_none = len(df_original[df_original['source'].isna()])
    if orig_none > 0:
        kept_none = len(df_filtered[df_filtered['source'].isna()])
        excl_none = len(df_excluded[df_excluded['source'].isna()])
        pct = (kept_none/orig_none*100) if orig_none > 0 else 0
        print(f"   {'Unknown':15} Orig: {orig_none:4} | Kept: {kept_none:4} ({pct:5.1f}%) | Excluded: {excl_none:4}")
    
    # Sentiment distribution before/after
    print(f"\n💭 SENTIMENT DISTRIBUTION:")
    print(f"\nBefore filtering:")
    print(df_original['sentiment'].value_counts())
    print(f"\nAfter filtering:")
    print(df_filtered['sentiment'].value_counts())
    
    sent_before = df_original['sentiment'].value_counts(normalize=True) * 100
    sent_after = df_filtered['sentiment'].value_counts(normalize=True) * 100
    
    print(f"\nPercentage comparison:")
    print(f"{'Sentiment':<10} {'Before':>8} {'After':>8} {'Change':>8}")
    print("-" * 40)
    for sent in ['positive', 'neutral', 'negative']:
        before = sent_before.get(sent, 0)
        after = sent_after.get(sent, 0)
        change = after - before
        print(f"{sent:<10} {before:7.1f}% {after:7.1f}% {change:+7.1f}%")
    
    # Save filtered data
    print(f"\n💾 Saving filtered data:")
    print(f"   Output: {output_file}")
    df_filtered_clean = df_filtered.drop(columns=['is_market_relevant'])
    df_filtered_clean.to_parquet(output_file, index=False)
    print(f"   ✓ Saved {len(df_filtered_clean):,} market-relevant articles")
    
    # Save excluded articles for review
    excluded_file = Path('data/processed/news/news_excluded_lifestyle.parquet')
    print(f"\n   Excluded articles saved to: {excluded_file}")
    df_excluded_clean = df_excluded.drop(columns=['is_market_relevant'])
    df_excluded_clean.to_parquet(excluded_file, index=False)
    
    # Sample excluded articles
    print(f"\n📝 SAMPLE EXCLUDED ARTICLES (for verification):")
    for idx, row in df_excluded.head(10).iterrows():
        print(f"\n  {row['source']:15} | {row['sentiment']:8} | {row['title'][:60]}")
    
    print("\n" + "=" * 80)
    print("✅ Filtering complete!")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"  1. Review filtered data: {output_file}")
    print(f"  2. Re-run sentiment analysis: analyze_sentiment_quality.py")
    print(f"  3. Use filtered data for feature engineering")
    print(f"\nTo restore original data:")
    print(f"  cp {backup_file} {input_file}")


if __name__ == "__main__":
    main()
