# 📈 Indian Stock Market Price Forecasting

A Streamlit web application that uses LSTM (Long Short-Term Memory) neural networks to forecast stock prices for Indian stocks listed on NSE.

## 🌟 Features

- **25+ Indian Stocks**: Includes popular stocks like Reliance, TCS, HDFC Bank, Infosys, and more
- **LSTM Neural Network**: Deep learning model with 3 LSTM layers for time series forecasting
- **Interactive UI**: User-friendly interface built with Streamlit
- **Real-time Data**: Fetches historical stock data from Yahoo Finance
- **Performance Metrics**: RMSE, MAE, and R² score evaluation
- **Visual Analytics**: Training history, prediction charts, and forecast visualizations
- **Customizable Parameters**: Adjust lookback period, epochs, batch size, and forecast days
- **Export Functionality**: Download forecast data as CSV

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone <your-repository-url>
cd indian-stock-forecast
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 🎯 How to Use

1. **Select a Stock**: Choose from 25+ popular Indian stocks in the sidebar
2. **Configure Parameters**:
   - Lookback Period: Number of historical days to consider (30-120)
   - Training Epochs: Number of training iterations (10-100)
   - Batch Size: Training batch size (16-64)
   - Forecast Days: Number of days to forecast ahead (1-30)
3. **Train & Predict**: Click the "Train Model & Predict" button
4. **View Results**: Analyze metrics, charts, and forecasts
5. **Download**: Export forecast data as CSV

## 📊 Model Architecture

The LSTM model consists of:
- **Input Layer**: Time series sequences (configurable lookback period)
- **LSTM Layer 1**: 50 units with return sequences
- **Dropout Layer 1**: 20% dropout for regularization
- **LSTM Layer 2**: 50 units with return sequences
- **Dropout Layer 2**: 20% dropout for regularization
- **LSTM Layer 3**: 50 units
- **Dropout Layer 3**: 20% dropout for regularization
- **Dense Output Layer**: 1 unit (predicted price)

**Optimizer**: Adam  
**Loss Function**: Mean Squared Error

## 📈 Available Stocks

- Reliance Industries
- TCS
- HDFC Bank
- Infosys
- ICICI Bank
- Bharti Airtel
- ITC
- State Bank of India
- Hindustan Unilever
- Bajaj Finance
- And 15+ more...

## 🔍 Performance Metrics

The application provides:
- **Train RMSE**: Root Mean Squared Error on training data
- **Test RMSE**: Root Mean Squared Error on test data
- **Test MAE**: Mean Absolute Error on test data
- **R² Score**: Coefficient of determination

## 📋 Output Visualizations

1. **Training History**: Loss curves for training and validation
2. **Predictions vs Actual**: Comparison of model predictions with actual prices
3. **Future Forecast**: Visual representation of predicted future prices
4. **Forecast Table**: Detailed day-by-day predictions

## ⚠️ Disclaimer

**This application is for educational purposes only.** Stock market predictions are inherently uncertain and should not be used as the sole basis for investment decisions. Always consult with qualified financial advisors before making investment decisions.

## 🛠️ Technologies Used

- **Streamlit**: Web application framework
- **TensorFlow/Keras**: Deep learning framework
- **scikit-learn**: Machine learning utilities
- **yfinance**: Yahoo Finance data API
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **matplotlib**: Data visualization

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

**Made with ❤️ for the Indian Stock Market**