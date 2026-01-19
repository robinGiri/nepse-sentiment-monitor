#!/usr/bin/env python3
"""Check sentiment analysis data"""
import pandas as pd
from pathlib import Path

# Load sentiment data
sent_file = Path('data/processed/news/news_with_sentiment.parquet')
if sent_file.exists():
    df = pd.read_parquet(sent_file)
    print(f'📊 SENTIMENT ANALYSIS DATA')
    print(f'=' * 60)
    print(f'Total articles: {len(df):,}')
    print(f'Columns: {len(df.columns)}')
    print(f'\nColumn names:')
    print(df.columns.tolist())
    
    if 'date' in df.columns:
        print(f'\n📅 Date range: {df["date"].min()} to {df["date"].max()}')
    
    # Check sentiment columns
    sent_cols = [c for c in df.columns if 'sentiment' in c.lower() or 'prob' in c.lower()]
    if sent_cols:
        print(f'\n💭 Sentiment columns: {sent_cols}')
        for col in sent_cols:
            if df[col].dtype in ['object', 'category']:
                print(f'\n{col} distribution:')
                print(df[col].value_counts())
            else:
                print(f'\n{col} stats:')
                print(df[col].describe())
    
    # Check by source
    if 'source' in df.columns:
        print(f'\n📰 Articles by source:')
        print(df['source'].value_counts())
    
    # Sample some articles
    print(f'\n📝 Sample articles (with sentiment):')
    sample_cols = ['published_date', 'title', 'source', 'sentiment', 'sentiment_score']
    available_cols = [c for c in sample_cols if c in df.columns]
    print(df[available_cols].head(5).to_string())
    
    # Show sentiment distribution by source
    if 'source' in df.columns and 'sentiment' in df.columns:
        print(f'\n📊 Sentiment distribution by source:')
        sent_by_source = pd.crosstab(df['source'], df['sentiment'], normalize='index') * 100
        print(sent_by_source.round(1).to_string())
    
    # Time series analysis if date available
    date_col = 'published_date' if 'published_date' in df.columns else 'date' if 'date' in df.columns else None
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        print(f'\n📅 Articles over time:')
        monthly = df.groupby(df[date_col].dt.to_period('M')).size()
        print(monthly.tail(10).to_string())
        
        # Sentiment over time
        print(f'\n💭 Sentiment trends (last 6 months):')
        df_recent = df[df[date_col] >= df[date_col].max() - pd.Timedelta(days=180)]
        sent_trend = df_recent.groupby([df_recent[date_col].dt.to_period('M'), 'sentiment']).size().unstack(fill_value=0)
        print(sent_trend.to_string())
else:
    print('❌ Sentiment file not found')
