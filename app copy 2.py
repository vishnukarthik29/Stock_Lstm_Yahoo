import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio

# Set plotly template
pio.templates.default = "plotly"

# Page configuration
st.set_page_config(page_title="Indian Stock Forecast", layout="wide", initial_sidebar_state="expanded")

# Title and description
st.title("📈 Indian Stock Market Price Forecasting")
st.markdown("### LSTM-based Time Series Prediction")

# Dictionary of popular Indian stocks
INDIAN_STOCKS = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Infosys": "INFY.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "ITC": "ITC.NS",
    "State Bank of India": "SBIN.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Bajaj Finance": "BAJFINANCE.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Larsen & Toubro": "LT.NS",
    "Asian Paints": "ASIANPAINT.NS",
    "HCL Technologies": "HCLTECH.NS",
    "Axis Bank": "AXISBANK.NS",
    "Maruti Suzuki": "MARUTI.NS",
    "Titan Company": "TITAN.NS",
    "Wipro": "WIPRO.NS",
    "Zydus Lifesciences": "ZYDUSLIFE.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "Sun Pharma": "SUNPHARMA.NS",
    "Adani Enterprises": "ADANIENT.NS",
    "Power Grid": "POWERGRID.NS",
    "Nestle India": "NESTLEIND.NS",
    "UltraTech Cement": "ULTRACEMCO.NS"
}

# Sidebar for stock selection and parameters
st.sidebar.header("📊 Stock Selection")
selected_stock_name = st.sidebar.selectbox(
    "Select Indian Stock",
    options=list(INDIAN_STOCKS.keys()),
    index=list(INDIAN_STOCKS.keys()).index("Zydus Lifesciences")
)
STOCK_SYMBOL = INDIAN_STOCKS[selected_stock_name]
st.sidebar.info(f"**Symbol:** {STOCK_SYMBOL}")

st.sidebar.header("⚙️ Model Parameters")
lookback = st.sidebar.slider("Lookback Period (days)", 30, 120, 60)
epochs = st.sidebar.slider("Training Epochs", 10, 100, 50)
batch_size = st.sidebar.slider("Batch Size", 16, 64, 32)
forecast_days = st.sidebar.slider("Forecast Days Ahead", 1, 30, 7)

@st.cache_data
def fetch_stock_data(symbol, years=5):
    """Fetch stock data from Yahoo Finance"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years*365)
    
    try:
        data = yf.download(symbol, start=start_date, end=end_date, progress=False)
        return data
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None

def prepare_data(data, lookback=60):
    """Prepare data for LSTM model"""
    # Use Close price
    df = data[['Close']].copy()
    
    # Min-Max Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)
    
    # Create sequences
    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i-lookback:i, 0])
        y.append(scaled_data[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    return X, y, scaler, df

def train_test_split_data(X, y, split_ratio=0.8):
    """Split data into train and test sets"""
    split_idx = int(len(X) * split_ratio)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    return X_train, X_test, y_train, y_test

def build_lstm_model(input_shape):
    """Build LSTM model with 3 LSTM layers and Dense layer"""
    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=50, return_sequences=True),
        Dropout(0.2),
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def forecast_future(model, last_sequence, scaler, days=7):
    """Forecast future stock prices"""
    predictions = []
    current_sequence = last_sequence.copy()
    
    for _ in range(days):
        # Predict next value
        pred = model.predict(current_sequence.reshape(1, -1, 1), verbose=0)
        predictions.append(pred[0, 0])
        
        # Update sequence
        current_sequence = np.append(current_sequence[1:], pred[0, 0])
    
    # Inverse transform predictions
    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
    return predictions

# Main app
st.subheader(f"Selected Stock: **{selected_stock_name}** ({STOCK_SYMBOL})")

if st.button("🚀 Train Model & Predict", type="primary"):
    with st.spinner(f"Fetching {selected_stock_name} stock data..."):
        stock_data = fetch_stock_data(STOCK_SYMBOL, years=5)
    
    if stock_data is not None and not stock_data.empty:
        # Display data info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Days", len(stock_data))
        with col2:
            current_price = float(stock_data['Close'].iloc[-1])
            st.metric("Current Price", f"₹{current_price:.2f}")
        with col3:
            max_price = float(stock_data['Close'].max())
            st.metric("52W High", f"₹{max_price:.2f}")
        with col4:
            min_price = float(stock_data['Close'].min())
            st.metric("52W Low", f"₹{min_price:.2f}")
        
        # Prepare data
        with st.spinner("Preparing data..."):
            X, y, scaler, df = prepare_data(stock_data, lookback=lookback)
            X_train, X_test, y_train, y_test = train_test_split_data(X, y)
        
        st.success(f"✅ Data prepared: {len(X_train)} training samples, {len(X_test)} test samples")
        
        # Build and train model
        with st.spinner("Building LSTM model..."):
            model = build_lstm_model((X_train.shape[1], 1))
            
        st.info("📊 Model Architecture:")
        st.text(f"LSTM Layer 1: 50 units (return sequences)")
        st.text(f"LSTM Layer 2: 50 units (return sequences)")
        st.text(f"LSTM Layer 3: 50 units")
        st.text(f"Dense Layer: 1 unit (output)")
        
        # Train model with progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        with st.spinner(f"Training model for {epochs} epochs..."):
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_test, y_test),
                verbose=0
            )
            progress_bar.progress(100)
            status_text.success("✅ Model training completed!")
        
        # Make predictions
        train_predictions = model.predict(X_train, verbose=0)
        test_predictions = model.predict(X_test, verbose=0)
        
        # Inverse transform
        train_predictions = scaler.inverse_transform(train_predictions)
        test_predictions = scaler.inverse_transform(test_predictions)
        y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
        y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
        
        # Calculate metrics
        train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_predictions))
        test_rmse = np.sqrt(mean_squared_error(y_test_actual, test_predictions))
        test_mae = mean_absolute_error(y_test_actual, test_predictions)
        test_r2 = r2_score(y_test_actual, test_predictions)
        
        # Display metrics
        st.header("📊 Model Performance Metrics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Train RMSE", f"₹{train_rmse:.2f}")
        with col2:
            st.metric("Test RMSE", f"₹{test_rmse:.2f}")
        with col3:
            st.metric("Test MAE", f"₹{test_mae:.2f}")
        with col4:
            st.metric("R² Score", f"{test_r2:.4f}")
        
        # Plot training history
        st.header("📈 Training History")
        fig_history = go.Figure()
        fig_history.add_trace(go.Scatter(
            y=history.history['loss'], 
            name='Training Loss', 
            mode='lines',
            line=dict(color='blue', width=2)
        ))
        fig_history.add_trace(go.Scatter(
            y=history.history['val_loss'], 
            name='Validation Loss', 
            mode='lines',
            line=dict(color='red', width=2)
        ))
        fig_history.update_layout(
            title='Model Loss During Training',
            xaxis_title='Epoch',
            yaxis_title='Loss',
            height=400,
            hovermode='x unified',
            template='plotly_white'
        )
        st.plotly_chart(fig_history, use_container_width=True)
        
        # Plot predictions vs actual
        st.header("🎯 Predictions vs Actual Prices")
        
        # Prepare data for plotting - FIXED: Ensure proper date alignment
        train_dates = stock_data.index[lookback:lookback+len(train_predictions)]
        test_dates = stock_data.index[lookback+len(train_predictions):lookback+len(train_predictions)+len(test_predictions)]
        
        # Debug information (optional - remove in production)
        st.write(f"Debug: Train predictions shape: {train_predictions.shape}, Test predictions shape: {test_predictions.shape}")
        st.write(f"Debug: Train dates length: {len(train_dates)}, Test dates length: {len(test_dates)}")
        
        fig_pred = go.Figure()
        
        # Add actual price
        fig_pred.add_trace(go.Scatter(
            x=stock_data.index, 
            y=stock_data['Close'].values,  # FIXED: Use .values to ensure proper format
            name='Actual Price', 
            mode='lines', 
            line=dict(color='blue', width=2)
        ))
        
        # Add train predictions
        fig_pred.add_trace(go.Scatter(
            x=train_dates, 
            y=train_predictions.flatten(), 
            name='Train Predictions', 
            mode='lines', 
            line=dict(color='green', width=2)
        ))
        
        # Add test predictions
        fig_pred.add_trace(go.Scatter(
            x=test_dates, 
            y=test_predictions.flatten(), 
            name='Test Predictions', 
            mode='lines', 
            line=dict(color='red', width=2)
        ))
        
        fig_pred.update_layout(
            title='Stock Price Predictions',
            xaxis_title='Date',
            yaxis_title='Price (₹)',
            height=500,
            hovermode='x unified',
            template='plotly_white',
            showlegend=True
        )
        st.plotly_chart(fig_pred, use_container_width=True)
        
        # Future forecast
        st.header("🔮 Future Price Forecast")
        last_sequence = X[-1].flatten()
        future_predictions = forecast_future(model, last_sequence, scaler, days=forecast_days)
        
        # Create future dates (business days only - exclude weekends)
        last_date = stock_data.index[-1]
        future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=forecast_days, freq='C')
        
        # Debug information
        st.write(f"Debug: Future predictions shape: {future_predictions.shape}, Future dates length: {len(future_dates)}")
        
        # Plot future forecast
        fig_forecast = go.Figure()
        
        # Historical data (last 60 days)
        fig_forecast.add_trace(go.Scatter(
            x=stock_data.index[-60:], 
            y=stock_data['Close'].iloc[-60:].values,  # FIXED: Use .values
            name='Historical Price', 
            mode='lines', 
            line=dict(color='blue', width=2)
        ))
        
        # Forecasted data
        fig_forecast.add_trace(go.Scatter(
            x=future_dates, 
            y=future_predictions.flatten(), 
            name='Forecasted Price', 
            mode='lines+markers', 
            line=dict(color='orange', width=2, dash='dash'),
            marker=dict(size=8)
        ))
        
        # FIXED: Get proper y-axis range for the vertical line
        historical_prices = stock_data['Close'].iloc[-60:].values.flatten()
        forecast_prices = future_predictions.flatten()
        
        y_min = min(historical_prices.min(), forecast_prices.min())
        y_max = max(historical_prices.max(), forecast_prices.max())
        
        # Add vertical line at forecast start
        fig_forecast.add_shape(
            type="line",
            x0=stock_data.index[-1],
            x1=stock_data.index[-1],
            y0=y_min,
            y1=y_max,
            line=dict(color="gray", width=2, dash="dash")
        )
        
        # Add annotation for the vertical line
        fig_forecast.add_annotation(
            x=stock_data.index[-1],
            y=y_max,
            text="Forecast Starts",
            showarrow=True,
            arrowhead=2,
            yshift=10
        )
        
        fig_forecast.update_layout(
            title=f'{forecast_days}-Day Price Forecast',
            xaxis_title='Date',
            yaxis_title='Price (₹)',
            height=500,
            hovermode='x unified',
            template='plotly_white',
            showlegend=True
        )
        st.plotly_chart(fig_forecast, use_container_width=True)
        
        # Display forecast table
        st.subheader("📅 Detailed Forecast")
        forecast_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted Price (₹)': future_predictions.flatten()
        })
        forecast_df['Date'] = forecast_df['Date'].dt.strftime('%Y-%m-%d')
        st.dataframe(forecast_df, use_container_width=True)
        
        # Additional insights
        st.header("💡 Insights")
        col1, col2 = st.columns(2)
        with col1:
            last_price = float(stock_data['Close'].iloc[-1])
            price_change = float(future_predictions[-1][0]) - last_price
            price_change_pct = (price_change / last_price) * 100
            st.metric(f"Expected Change ({forecast_days} days)", 
                     f"₹{price_change:.2f}", 
                     f"{price_change_pct:.2f}%")
        with col2:
            avg_forecast = float(future_predictions.mean())
            st.metric("Average Forecasted Price", f"₹{avg_forecast:.2f}")
        
        # Download data
        st.download_button(
            label="📥 Download Forecast Data",
            data=forecast_df.to_csv(index=False),
            file_name=f"{selected_stock_name.replace(' ', '_')}_forecast_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

else:
    st.info("👆 Click the button above to start training and forecasting!")
    
    # Display some info about the stock
    st.markdown(f"""
    ### About This App
    
    This application uses a **Long Short-Term Memory (LSTM)** neural network to forecast stock prices for various **Indian stocks** listed on NSE.
    
    **Available Stocks:** 25+ popular Indian stocks including Reliance, TCS, HDFC Bank, Infosys, and more.
    
    **Model Architecture:**
    - 3 LSTM layers with 50 units each
    - Dropout layers (0.2) for regularization
    - 1 Dense output layer
    
    **Features:**
    - Historical data from last 5 years
    - Min-Max scaling for normalization
    - Train/Test split (80/20)
    - Performance metrics (RMSE, MAE, R²)
    - Future price forecasting (business days only)
    
    **Note:** Stock predictions are for educational purposes only. Always consult financial advisors before making investment decisions.
    """)

# Footer
st.markdown("---")
st.markdown("*Data source: Yahoo Finance | Model: LSTM Neural Network*")