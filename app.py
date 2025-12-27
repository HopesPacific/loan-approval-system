from fastapi import FastAPI, Request, Depends, HTTPException, status, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, init_db, test_connection, User, Prediction
from auth import router as auth_router
from auth_utils import get_current_active_user
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd
import uvicorn
from datetime import datetime
import io
import warnings

# Suppress sklearn feature name warnings
warnings.filterwarnings('ignore', message='X does not have valid feature names')

# Initialize FastAPI app
app = FastAPI(
    title="Loan Prediction System",
    description="ML-powered loan approval prediction with authentication",
    version="1.0.0"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware to limit request body size
MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB in bytes

@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    """Middleware to check upload size before processing"""
    if request.method == "POST":
        content_length = request.headers.get("content-length")
        if content_length:
            content_length = int(content_length)
            if content_length > MAX_UPLOAD_SIZE:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": f"File too large. Maximum size is {MAX_UPLOAD_SIZE / (1024*1024):.0f} MB"
                    }
                )
    
    response = await call_next(request)
    return response

# Include authentication router
app.include_router(auth_router)
print("✅ Auth router included successfully")

# Initialize database
@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    print("🚀 Starting Loan Prediction System...")
    print("📊 Initializing database...")
    
    if test_connection():
        init_db()
        print("✅ Database initialized successfully!")
    else:
        print("❌ Database connection failed!")

# Load ML Model
print("🤖 Loading ML model...")
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    feature_names = joblib.load('feature_names.pkl')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Pydantic Models
class PredictionRequest(BaseModel):
    name: Optional[str] = None
    annual_income: float
    debt_to_income_ratio: float
    credit_score: int
    loan_amount: float
    interest_rate: float
    gender: str
    marital_status: str
    education_level: str
    employment_status: str
    loan_purpose: str
    grade_subgrade: str

class PredictionResponse(BaseModel):
    prediction: str
    prediction_value: int
    approval_probability: float
    rejection_probability: float

# Serve static files (HTML, CSS, JS)
@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Redirect to login page"""
    return FileResponse('login.html')

@app.get("/login.html", response_class=HTMLResponse)
async def login_page():
    return FileResponse('login.html')

@app.get("/register.html", response_class=HTMLResponse)
async def register_page():
    return FileResponse('register.html')

@app.get("/forgot-password.html", response_class=HTMLResponse)
async def forgot_password_page():
    return FileResponse('forgot-password.html')

@app.get("/reset-password.html", response_class=HTMLResponse)
async def reset_password_page():
    return FileResponse('reset-password.html')

@app.get("/index.html", response_class=HTMLResponse)
async def index_page():
    return FileResponse('index.html')

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "database_connected": test_connection(),
        "max_upload_size_mb": MAX_UPLOAD_SIZE / (1024 * 1024)
    }

# Prediction endpoint (protected)
@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """Make loan prediction (requires authentication)"""
    
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model not loaded"
        )
    
    try:
        # Create DataFrame
        test_data = pd.DataFrame({
            'annual_income': [request.annual_income],
            'debt_to_income_ratio': [request.debt_to_income_ratio],
            'credit_score': [request.credit_score],
            'loan_amount': [request.loan_amount],
            'interest_rate': [request.interest_rate],
            'gender': [request.gender],
            'marital_status': [request.marital_status],
            'education_level': [request.education_level],
            'employment_status': [request.employment_status],
            'loan_purpose': [request.loan_purpose],
            'grade_subgrade': [request.grade_subgrade]
        })
        
        # Encode categorical features
        categorical_features = ['gender', 'marital_status', 'education_level', 
                               'employment_status', 'loan_purpose', 'grade_subgrade']
        
        for col in categorical_features:
            if col in label_encoders:
                le = label_encoders[col]
                try:
                    test_data[col] = le.transform(test_data[col])
                except ValueError:
                    test_data[col] = 0
        
        # Ensure column order
        test_data = test_data[feature_names]
        
        # Scale features (keep as DataFrame to preserve feature names)
        test_data_scaled = pd.DataFrame(
            scaler.transform(test_data),
            columns=feature_names
        )
        
        # Make prediction
        prediction = model.predict(test_data_scaled)[0]
        prediction_proba = model.predict_proba(test_data_scaled)[0]
        
        # Save prediction to database
        db_prediction = Prediction(
            name=request.name,
            annual_income=request.annual_income,
            debt_to_income_ratio=request.debt_to_income_ratio,
            credit_score=request.credit_score,
            loan_amount=request.loan_amount,
            interest_rate=request.interest_rate,
            gender=request.gender,
            marital_status=request.marital_status,
            education_level=request.education_level,
            employment_status=request.employment_status,
            loan_purpose=request.loan_purpose,
            grade_subgrade=request.grade_subgrade,
            prediction=int(prediction),
            probability=float(prediction_proba[1]),
            user_id=current_user.id
        )
        db.add(db_prediction)
        db.commit()
        
        result = {
            'prediction': 'APPROVED' if prediction == 1 else 'REJECTED',
            'prediction_value': int(prediction),
            'approval_probability': float(prediction_proba[1]),
            'rejection_probability': float(prediction_proba[0])
        }
        
        print(f"✅ Prediction made for user {current_user.username}: {result['prediction']}")
        return result
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

# Get user's prediction history
@app.get("/predictions/history")
async def get_prediction_history(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """Get user's prediction history"""
    predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id
    ).order_by(Prediction.created_at.desc()).limit(50).all()
    
    return {
        "total": len(predictions),
        "predictions": [
            {
                "id": p.id,
                "name": p.name,
                "prediction": "APPROVED" if p.prediction == 1 else "REJECTED",
                "probability": p.probability,
                "loan_amount": p.loan_amount,
                "annual_income": p.annual_income,
                "credit_score": p.credit_score,
                "created_at": p.created_at.isoformat()
            }
            for p in predictions
        ]
    }

# Batch prediction endpoint (protected) - OPTIMIZED VERSION
@app.post("/batch_predict")
async def batch_predict(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """Handle batch predictions from CSV (requires authentication) - OPTIMIZED"""
    
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model not loaded"
        )
    
    # Check file type
    if not file.filename.endswith('.csv'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV files are supported"
        )
    
    try:
        # Read CSV with size limit check
        contents = await file.read()
        file_size_mb = len(contents) / (1024 * 1024)
        
        print(f"📂 Processing batch file: {file.filename}")
        print(f"📊 File size: {file_size_mb:.2f} MB")
        
        # Limit to 100MB
        if file_size_mb > 100:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large ({file_size_mb:.2f} MB). Maximum size is 100 MB."
            )
        
        # Read CSV
        df = pd.read_csv(io.BytesIO(contents))
        total_rows = len(df)
        print(f"📋 Total applications: {total_rows}")
        
        if total_rows == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="CSV file is empty"
            )
        
        # Validate required columns
        required_columns = [
            'annual_income', 'debt_to_income_ratio', 'credit_score',
            'loan_amount', 'interest_rate', 'gender', 'marital_status',
            'education_level', 'employment_status', 'loan_purpose', 'grade_subgrade'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required columns: {', '.join(missing_columns)}"
            )
        
        start_time = datetime.now()
        
        # OPTIMIZED: Process all data at once instead of row-by-row
        try:
            # Select only required columns
            batch_data = df[required_columns].copy()
            
            # Encode categorical features for entire dataset
            categorical_features = ['gender', 'marital_status', 'education_level', 
                                  'employment_status', 'loan_purpose', 'grade_subgrade']
            
            for col in categorical_features:
                if col in label_encoders:
                    try:
                        # Transform all values at once
                        batch_data[col] = label_encoders[col].transform(batch_data[col])
                    except ValueError as e:
                        # Handle unknown categories - set to mode or 0
                        print(f"⚠️ Unknown categories in {col}, using default encoding")
                        valid_values = set(label_encoders[col].classes_)
                        batch_data[col] = batch_data[col].apply(
                            lambda x: label_encoders[col].transform([x])[0] if x in valid_values else 0
                        )
            
            # Ensure column order
            batch_data = batch_data[feature_names]
            
            # Scale all features at once
            batch_data_scaled = pd.DataFrame(
                scaler.transform(batch_data),
                columns=feature_names
            )
            
            # Make predictions for entire dataset at once (MUCH FASTER!)
            predictions_array = model.predict(batch_data_scaled)
            predictions_proba = model.predict_proba(batch_data_scaled)
            
            # Build results
            predictions = []
            for idx, (pred, proba) in enumerate(zip(predictions_array, predictions_proba)):
                predictions.append({
                    'row_number': idx + 1,
                    'prediction': 'APPROVED' if pred == 1 else 'REJECTED',
                    'approval_probability': float(proba[1]),
                    'rejection_probability': float(proba[0])
                })
            
            successful = total_rows
            failed = 0
            
        except Exception as e:
            print(f"❌ Batch processing error: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error processing batch: {str(e)}"
            )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        approved = sum(1 for p in predictions if p['prediction'] == 'APPROVED')
        rejected = len(predictions) - approved
        
        print(f"✅ Batch prediction complete in {processing_time:.2f}s")
        print(f"   Processing speed: {total_rows/processing_time:.0f} rows/second")
        print(f"   Successful: {successful}, Failed: {failed}")
        print(f"   Approved: {approved}, Rejected: {rejected}")
        
        return {
            'predictions': predictions,
            'summary': {
                'total': total_rows,
                'successful': successful,
                'failed': failed,
                'approved': approved,
                'rejected': rejected,
                'approval_rate': (approved / successful * 100) if successful > 0 else 0,
                'processing_time_seconds': round(processing_time, 2),
                'file_size_mb': round(file_size_mb, 2),
                'rows_per_second': round(total_rows / processing_time, 0) if processing_time > 0 else 0
            }
        }
        
    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV file is empty or invalid"
        )
    except pd.errors.ParserError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"CSV parsing error: {str(e)}"
        )
    except Exception as e:
        print(f"❌ Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction error: {str(e)}"
        )

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Loan Prediction System with Authentication Starting...")
    print("="*70)
    print("🌐 API Server: http://127.0.0.1:8000")
    print("📚 API Docs: http://127.0.0.1:8000/docs")
    print("📝 Register: http://127.0.0.1:8000/register.html")
    print("🔐 Login: http://127.0.0.1:8000/login.html")
    print("="*70)
    print("📋 Authentication Endpoints:")
    print("   POST /auth/register - Register new user")
    print("   POST /auth/login - Login user")
    print("   POST /auth/forgot-password - Request password reset")
    print("   POST /auth/reset-password - Reset password")
    print("   GET  /auth/me - Get current user")
    print("="*70)
    print("🔮 Prediction Endpoints (Protected):")
    print("   POST /predict - Single prediction")
    print("   POST /batch_predict - Batch predictions (Max: 100 MB)")
    print("   GET  /predictions/history - Get prediction history")
    print("="*70 + "\n")
    
    # Run with increased limits
    uvicorn.run(
        app, 
        host="127.0.0.1", 
        port=8000,
        limit_concurrency=1000,
        timeout_keep_alive=300
    )