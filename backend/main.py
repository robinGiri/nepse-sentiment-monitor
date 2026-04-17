"""
NEPSE Sentiment Monitor - Backend API
Provides sentiment analysis data from the data platform
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import requests
import os
from pathlib import Path

app = FastAPI(
    title="NEPSE Sentiment Monitor API",
    version="1.0.0",
    description="Sentiment analysis dashboard for NEPSE news"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
DATA_PLATFORM_URL = os.getenv("DATA_PLATFORM_URL", "http://localhost:8000")
DATA_PATH = Path(os.getenv("DATA_PATH", "../nepse-data-platform/data"))


def clean_for_json(obj: Any) -> Any:
    """Clean data for JSON serialization"""
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    elif isinstance(obj, (pd.Timestamp, datetime)):
        return str(obj)
    elif pd.isna(obj):
        return None
    return obj


def load_news_data() -> pd.DataFrame:
    """Load news data with transformer sentiment from the data platform"""
    # Primary: use pre-computed transformer sentiment (much better than keyword matching)
    sentiment_path = DATA_PATH / "processed" / "news" / "news_with_sentiment.parquet"
    if sentiment_path.exists():
        try:
            df = pd.read_parquet(sentiment_path)
            if 'published_date' in df.columns:
                df['date'] = pd.to_datetime(df['published_date'], errors='coerce')
            elif 'scraped_at' in df.columns:
                df['date'] = pd.to_datetime(df['scraped_at'], errors='coerce')
            # Map sentiment_score to score for consistency
            if 'sentiment_score' in df.columns and 'score' not in df.columns:
                df['score'] = df['sentiment_score']
            if 'sentiment_confidence' in df.columns and 'score' not in df.columns:
                df['score'] = df['sentiment_confidence']
            if 'score' not in df.columns:
                df['score'] = 0.0
            return df
        except Exception as e:
            print(f"Error loading sentiment data: {e}")

    # Fallback: load raw news and apply keyword sentiment
    news_path = DATA_PATH / "raw" / "news"
    all_news = []

    if news_path.exists():
        for portal in news_path.iterdir():
            if portal.is_dir():
                for parquet_file in portal.rglob("*.parquet"):
                    try:
                        df = pd.read_parquet(parquet_file)
                        df['source'] = portal.name
                        all_news.append(df)
                    except Exception as e:
                        print(f"Error loading {parquet_file}: {e}")

    if all_news:
        combined = pd.concat(all_news, ignore_index=True)
        if 'published_date' in combined.columns:
            combined['date'] = pd.to_datetime(combined['published_date'], errors='coerce')
        elif 'scraped_at' in combined.columns:
            combined['date'] = pd.to_datetime(combined['scraped_at'], errors='coerce')
        # Apply keyword sentiment as fallback
        title_col = 'title' if 'title' in combined.columns else combined.columns[0]
        results = combined[title_col].apply(analyze_sentiment)
        combined['sentiment'] = results.apply(lambda x: x['sentiment'])
        combined['score'] = results.apply(lambda x: x['score'])
        return combined

    return pd.DataFrame()


def analyze_sentiment(text: str) -> dict:
    """Simple keyword-based sentiment analysis (can be replaced with ML model)"""
    if not text or not isinstance(text, str):
        return {'sentiment': 'neutral', 'score': 0.0}
    
    text_lower = text.lower()
    
    # Nepali/English financial keywords
    positive_words = [
        'बृद्धि', 'उकालो', 'profit', 'gain', 'bullish', 'growth', 'increase', 'rise',
        'positive', 'strong', 'surge', 'rally', 'boom', 'uptick', 'advance', 'soar',
        'लाभ', 'वृद्धि', 'सकारात्मक', 'उच्च', 'record', 'high', 'optimistic'
    ]
    
    negative_words = [
        'घट्यो', 'ओरालो', 'loss', 'decline', 'bearish', 'fall', 'decrease', 'drop',
        'negative', 'weak', 'crash', 'plunge', 'slump', 'downturn', 'tumble',
        'हानि', 'गिरावट', 'नकारात्मक', 'न्यून', 'low', 'concern', 'worry', 'fear'
    ]
    
    pos_count = sum(1 for word in positive_words if word in text_lower)
    neg_count = sum(1 for word in negative_words if word in text_lower)
    
    if pos_count > neg_count:
        score = min(pos_count / (pos_count + neg_count + 1), 1.0)
        return {'sentiment': 'positive', 'score': score}
    elif neg_count > pos_count:
        score = -min(neg_count / (pos_count + neg_count + 1), 1.0)
        return {'sentiment': 'negative', 'score': score}
    else:
        return {'sentiment': 'neutral', 'score': 0.0}


@app.get("/api/health")
async def health_check():
    """Health check"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/api/sentiment/summary")
async def get_sentiment_summary(days: int = Query(7, ge=1, le=365)):
    """Get overall sentiment summary"""
    df = load_news_data()
    
    if df.empty:
        return JSONResponse(content={
            "total_articles": 0,
            "sentiment_distribution": {"positive": 0, "neutral": 0, "negative": 0},
            "overall_sentiment": "neutral",
            "overall_score": 0.0
        })
    
    # Filter by days
    if 'date' in df.columns:
        cutoff = datetime.now() - timedelta(days=days)
        df = df[df['date'] >= cutoff]
    
    # Sentiment already computed by load_news_data (transformer or keyword fallback)
    sentiment_counts = df['sentiment'].value_counts().to_dict() if 'sentiment' in df.columns else {}
    total = len(df)
    
    distribution = {
        'positive': sentiment_counts.get('positive', 0),
        'neutral': sentiment_counts.get('neutral', 0),
        'negative': sentiment_counts.get('negative', 0)
    }
    
    # Calculate overall sentiment
    avg_score = df['score'].mean()
    if avg_score > 0.1:
        overall = 'bullish'
    elif avg_score < -0.1:
        overall = 'bearish'
    else:
        overall = 'neutral'
    
    result = {
        "total_articles": total,
        "sentiment_distribution": distribution,
        "sentiment_percentages": {
            k: round(v / total * 100, 1) if total > 0 else 0 
            for k, v in distribution.items()
        },
        "overall_sentiment": overall,
        "overall_score": round(avg_score, 3),
        "date_range": {
            "start": str(df['date'].min()) if 'date' in df.columns and not df.empty else None,
            "end": str(df['date'].max()) if 'date' in df.columns and not df.empty else None
        }
    }
    
    return JSONResponse(content=clean_for_json(result))


@app.get("/api/sentiment/by-source")
async def get_sentiment_by_source(days: int = Query(7, ge=1, le=365)):
    """Get sentiment breakdown by news source"""
    df = load_news_data()
    
    if df.empty:
        return JSONResponse(content={"sources": []})
    
    # Filter by days
    if 'date' in df.columns:
        cutoff = datetime.now() - timedelta(days=days)
        df = df[df['date'] >= cutoff]
    
    # Sentiment already computed by load_news_data
    # Group by source
    sources = []
    for source, group in df.groupby('source'):
        sentiment_counts = group['sentiment'].value_counts().to_dict()
        sources.append({
            "source": source,
            "total_articles": len(group),
            "positive": sentiment_counts.get('positive', 0),
            "neutral": sentiment_counts.get('neutral', 0),
            "negative": sentiment_counts.get('negative', 0),
            "avg_score": round(group['score'].mean(), 3)
        })
    
    return JSONResponse(content=clean_for_json({"sources": sources}))


@app.get("/api/sentiment/trend")
async def get_sentiment_trend(days: int = Query(14, ge=1, le=365)):
    """Get daily sentiment trend"""
    df = load_news_data()
    
    if df.empty:
        return JSONResponse(content={"trend": []})
    
    # Filter by days
    if 'date' in df.columns:
        cutoff = datetime.now() - timedelta(days=days)
        df = df[df['date'] >= cutoff]
    
    # Sentiment already computed by load_news_data
    # Group by date
    df['date_only'] = df['date'].dt.date
    daily = df.groupby('date_only').agg({
        'score': 'mean',
        'source': 'count'
    }).reset_index()
    daily.columns = ['date', 'avg_score', 'article_count']
    daily = daily.sort_values('date')
    
    trend = []
    for _, row in daily.iterrows():
        trend.append({
            "date": str(row['date']),
            "avg_score": round(row['avg_score'], 3),
            "article_count": int(row['article_count'])
        })
    
    return JSONResponse(content=clean_for_json({"trend": trend}))


@app.get("/api/news/recent")
async def get_recent_news(limit: int = Query(20, ge=1, le=100)):
    """Get recent news articles with sentiment"""
    df = load_news_data()
    
    if df.empty:
        return JSONResponse(content={"articles": []})
    
    # Sort by date
    if 'date' in df.columns:
        df = df.sort_values('date', ascending=False)
    
    # Limit
    df = df.head(limit)
    
    # Sentiment already computed by load_news_data
    articles = []
    title_col = 'title' if 'title' in df.columns else df.columns[0]
    
    articles = []
    for _, row in df.iterrows():
        articles.append({
            "title": row.get('title', row.get(title_col, 'No title')),
            "source": row.get('source', 'Unknown'),
            "date": str(row.get('date', '')),
            "url": row.get('url', row.get('link', '')),
            "sentiment": row['sentiment'],
            "score": round(row['score'], 3)
        })
    
    return JSONResponse(content=clean_for_json({"articles": articles}))


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Sentiment Dashboard UI"""
    html = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>NEPSE Sentiment Monitor</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            .sentiment-positive { color: #10b981; }
            .sentiment-negative { color: #ef4444; }
            .sentiment-neutral { color: #6b7280; }
            .bg-positive { background-color: #10b981; }
            .bg-negative { background-color: #ef4444; }
            .bg-neutral { background-color: #6b7280; }
        </style>
    </head>
    <body class="bg-gray-900 text-gray-100 min-h-screen">
        <div class="container mx-auto px-4 py-8">
            <h1 class="text-3xl font-bold mb-2">📰 NEPSE Sentiment Monitor</h1>
            <p class="text-gray-400 mb-6">Real-time market mood tracking from Nepali news portals</p>
            
            <!-- Summary Cards -->
            <div id="summary" class="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
                <div class="bg-gray-800 rounded-lg p-6">
                    <div class="text-gray-400 text-sm mb-1">Overall Mood</div>
                    <div id="overallMood" class="text-3xl font-bold">-</div>
                </div>
                <div class="bg-gray-800 rounded-lg p-6">
                    <div class="text-gray-400 text-sm mb-1">Sentiment Score</div>
                    <div id="overallScore" class="text-3xl font-bold">-</div>
                </div>
                <div class="bg-gray-800 rounded-lg p-6">
                    <div class="text-gray-400 text-sm mb-1">Articles Analyzed</div>
                    <div id="totalArticles" class="text-3xl font-bold">-</div>
                </div>
                <div class="bg-gray-800 rounded-lg p-6">
                    <div class="text-gray-400 text-sm mb-1">Time Period</div>
                    <div id="timePeriod" class="text-xl font-bold">Last 7 days</div>
                </div>
            </div>
            
            <!-- Charts Row -->
            <div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-8">
                <!-- Sentiment Distribution -->
                <div class="bg-gray-800 rounded-lg p-6">
                    <h2 class="text-xl font-semibold mb-4">Sentiment Distribution</h2>
                    <div class="flex items-center justify-center h-64">
                        <canvas id="pieChart"></canvas>
                    </div>
                </div>
                
                <!-- Sentiment Trend -->
                <div class="bg-gray-800 rounded-lg p-6">
                    <h2 class="text-xl font-semibold mb-4">7-Day Sentiment Trend</h2>
                    <div class="h-64">
                        <canvas id="trendChart"></canvas>
                    </div>
                </div>
            </div>
            
            <!-- Source Breakdown -->
            <div class="bg-gray-800 rounded-lg p-6 mb-8">
                <h2 class="text-xl font-semibold mb-4">Sentiment by Source</h2>
                <div id="sourceBreakdown" class="grid grid-cols-2 md:grid-cols-4 gap-4">
                    <!-- Filled by JS -->
                </div>
            </div>
            
            <!-- Recent News -->
            <div class="bg-gray-800 rounded-lg p-6">
                <h2 class="text-xl font-semibold mb-4">Recent News</h2>
                <div id="newsFeed" class="space-y-3 max-h-96 overflow-y-auto">
                    <!-- Filled by JS -->
                </div>
            </div>
        </div>
        
        <script>
            let pieChart, trendChart;
            
            async function loadData() {
                try {
                    // Load summary
                    const summaryRes = await fetch('/api/sentiment/summary?days=7');
                    const summary = await summaryRes.json();
                    
                    document.getElementById('overallMood').textContent = 
                        summary.overall_sentiment.toUpperCase();
                    document.getElementById('overallMood').className = 
                        'text-3xl font-bold sentiment-' + 
                        (summary.overall_sentiment === 'bullish' ? 'positive' : 
                         summary.overall_sentiment === 'bearish' ? 'negative' : 'neutral');
                    
                    document.getElementById('overallScore').textContent = 
                        (summary.overall_score >= 0 ? '+' : '') + summary.overall_score.toFixed(2);
                    document.getElementById('totalArticles').textContent = 
                        summary.total_articles.toLocaleString();
                    
                    // Pie chart
                    const pieCtx = document.getElementById('pieChart').getContext('2d');
                    if (pieChart) pieChart.destroy();
                    pieChart = new Chart(pieCtx, {
                        type: 'doughnut',
                        data: {
                            labels: ['Positive', 'Neutral', 'Negative'],
                            datasets: [{
                                data: [
                                    summary.sentiment_distribution.positive,
                                    summary.sentiment_distribution.neutral,
                                    summary.sentiment_distribution.negative
                                ],
                                backgroundColor: ['#10b981', '#6b7280', '#ef4444']
                            }]
                        },
                        options: {
                            responsive: true,
                            plugins: {
                                legend: { position: 'bottom', labels: { color: '#9ca3af' } }
                            }
                        }
                    });
                    
                    // Load trend
                    const trendRes = await fetch('/api/sentiment/trend?days=14');
                    const trend = await trendRes.json();
                    
                    const trendCtx = document.getElementById('trendChart').getContext('2d');
                    if (trendChart) trendChart.destroy();
                    trendChart = new Chart(trendCtx, {
                        type: 'line',
                        data: {
                            labels: trend.trend.map(t => t.date.slice(5)),
                            datasets: [{
                                label: 'Sentiment Score',
                                data: trend.trend.map(t => t.avg_score),
                                borderColor: '#3b82f6',
                                backgroundColor: 'rgba(59, 130, 246, 0.1)',
                                fill: true,
                                tension: 0.4
                            }]
                        },
                        options: {
                            responsive: true,
                            maintainAspectRatio: false,
                            scales: {
                                y: { 
                                    min: -1, max: 1,
                                    grid: { color: '#374151' },
                                    ticks: { color: '#9ca3af' }
                                },
                                x: { 
                                    grid: { color: '#374151' },
                                    ticks: { color: '#9ca3af' }
                                }
                            },
                            plugins: {
                                legend: { display: false }
                            }
                        }
                    });
                    
                    // Load sources
                    const sourcesRes = await fetch('/api/sentiment/by-source?days=7');
                    const sources = await sourcesRes.json();
                    
                    const sourceDiv = document.getElementById('sourceBreakdown');
                    sourceDiv.innerHTML = sources.sources.map(s => `
                        <div class="bg-gray-700 rounded-lg p-4">
                            <div class="font-medium mb-2">${s.source}</div>
                            <div class="text-sm text-gray-400">${s.total_articles} articles</div>
                            <div class="flex gap-2 mt-2 text-xs">
                                <span class="text-green-400">+${s.positive}</span>
                                <span class="text-gray-400">${s.neutral}</span>
                                <span class="text-red-400">-${s.negative}</span>
                            </div>
                        </div>
                    `).join('');
                    
                    // Load news
                    const newsRes = await fetch('/api/news/recent?limit=20');
                    const news = await newsRes.json();
                    
                    const newsDiv = document.getElementById('newsFeed');
                    newsDiv.innerHTML = news.articles.map(a => `
                        <div class="flex items-start gap-3 p-3 bg-gray-700 rounded-lg">
                            <div class="w-3 h-3 rounded-full mt-1.5 flex-shrink-0 bg-${
                                a.sentiment === 'positive' ? 'positive' : 
                                a.sentiment === 'negative' ? 'negative' : 'neutral'
                            }"></div>
                            <div class="flex-1 min-w-0">
                                <div class="font-medium truncate">${a.title}</div>
                                <div class="text-sm text-gray-400 flex gap-3">
                                    <span>${a.source}</span>
                                    <span>${a.date.split(' ')[0]}</span>
                                    <span class="sentiment-${a.sentiment}">${a.score >= 0 ? '+' : ''}${a.score}</span>
                                </div>
                            </div>
                        </div>
                    `).join('');
                    
                } catch (error) {
                    console.error('Error loading data:', error);
                }
            }
            
            // Load on start and refresh every 5 minutes
            loadData();
            setInterval(loadData, 5 * 60 * 1000);
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
