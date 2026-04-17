# NEPSE Sentiment Monitor

**Independent Sentiment Analysis Dashboard for Market Pulse Tracking**

Monitors news sentiment from Nepali financial portals to provide market mood insights. This is a **standalone monitoring application** that tracks sentiment trends separately from market predictions.

## 🎯 Purpose

Independent sentiment tracking application:
- Monitors news sentiment from 5+ Nepali portals
- Tracks market mood (bullish/bearish/neutral)
- Visualizes sentiment trends over time
- **Note**: Does NOT make price predictions - pure sentiment monitoring

## 📰 Features

### Sentiment Tracking
- Real-time news sentiment classification (positive/negative/neutral)
- 7-day sentiment trends
- Source-wise sentiment breakdown
- Article volume tracking

### Dashboard
- Sentiment overview (bullish/bearish/neutral percentage)
- Recent news feed with sentiment scores
- Historical sentiment charts
- Source credibility indicators

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Access to [nepse-data-platform](https://github.com/robinGiri/nepse-data-platform) API

### Installation

```bash
# Clone repository
git clone https://github.com/robinGiri/nepse-sentiment-monitor.git
cd nepse-sentiment-monitor

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up configuration
cp .env.example .env
# Edit .env with your data platform URL
```

### Running the Dashboard

```bash
# Start backend API
cd backend
uvicorn main:app --reload --port 8002

# Start frontend in another terminal
cd frontend
npm install
npm run dev

# Open browser
open http://localhost:5174
```

## 📦 Repository Structure

```
nepse-sentiment-monitor/
├── backend/                   # Sentiment API
│   ├── main.py               # FastAPI app
│   └── requirements.txt
├── frontend/                  # React dashboard
│   ├── src/
│   │   ├── SentimentDashboard.jsx
│   │   └── components/
│   ├── package.json
│   └── vite.config.js
├── scripts/                   # Utility scripts
│   └── fetch_sentiment.py    # Download from data platform
└── requirements.txt
```

## 🔌 Data Integration

Consumes sentiment data from **nepse-data-platform**:

```python
# scripts/fetch_sentiment.py
from nepse_data_client import DataClient

client = DataClient(api_url="http://localhost:8000")

# Fetch sentiment features
sentiment = client.get_sentiment_data(days=90)

# Display recent news
print(sentiment.tail(10))
```

## 📊 API Endpoints

```bash
# Get sentiment overview
GET /api/sentiment/overview
Response: {
  "trend": "bullish",
  "avg_score": 0.65,
  "total_articles": 145,
  "date_range": "2026-01-12 to 2026-01-19",
  "breakdown": {
    "positive": 0.35,
    "neutral": 0.50,
    "negative": 0.15
  }
}

# Get recent news with sentiment
GET /api/sentiment/news?days=7

# Get sentiment by source
GET /api/sentiment/by-source
```

## 🎨 Dashboard Features

### Sentiment Overview
- Current market mood indicator
- 7-day sentiment trend chart
- Positive/neutral/negative breakdown pie chart

### News Feed
- Recent articles with sentiment badges
- Source indicators
- Publication timestamps
- Direct links to original articles

### Analytics
- Sentiment distribution over time
- Source-wise sentiment comparison
- Volume trends (articles per day)

## 📈 Future Enhancements

### Phase 1 (Current)
- ✅ Basic sentiment tracking
- ✅ Dashboard visualization
- ✅ News feed

### Phase 2 (Future)
- 🔄 Real-time alerts (sudden sentiment shifts)
- 🔄 Entity extraction (company/sector mentions)
- 🔄 Sentiment correlation analysis

### Phase 3 (Post-Research)
- 🔮 Optional sentiment-enhanced predictions
- 🔮 A/B testing with market model
- 🔮 Sentiment signal quality metrics

## ⚠️ Important Notes

### Why Separate from Predictions?

1. **Data Quality**: Current sentiment data is 95% neutral (insufficient signal)
2. **Transparency**: Keep model drivers clear (market-only vs sentiment-enhanced)
3. **Future Integration**: When data improves, can optionally merge insights

### Not a Trading Signal

This dashboard tracks **market mood**, not price movements. It's designed for:
- Understanding news cycles
- Tracking media sentiment
- Research and analysis

**Do NOT use sentiment alone for trading decisions.**

## 🔧 Configuration

### Environment Variables (`.env`)
```bash
# Data Platform Connection
DATA_PLATFORM_URL=http://localhost:8000

# API Settings
API_HOST=0.0.0.0
API_PORT=8002

# Sentiment Model
MODEL_PATH=./models/sentiment_classifier.pkl
CONFIDENCE_THRESHOLD=0.7
```

## 🤝 Contributing

Improvements welcome! Focus areas:
- Better sentiment classification models
- Entity recognition
- Real-time news streaming
- Sentiment-market correlation studies

## 🔗 Related Repositories

- **[nepse-data-platform](https://github.com/robinGiri/nepse-data-platform)**: Upstream data source
- **[nepse-market-predictor](https://github.com/robinGiri/nepse-market-predictor)**: Independent market predictions

## 📧 Contact

Robin Giri - [@robinGiri](https://github.com/robinGiri)

---

**⚠️ RESEARCH & MONITORING PURPOSE ONLY**

Sentiment tracking is for understanding market mood, not making investment decisions.

---

**Status**: Active Development  
**Last Updated**: January 19, 2026  
**Version**: 1.0.0
# nepse-sentiment-monitor
