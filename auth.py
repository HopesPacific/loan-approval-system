from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from datetime import timedelta
from database import get_db, User
from auth_schemas import (
    UserRegister, Token, UserResponse,
    PasswordChange, ForgotPasswordRequest, ResetPasswordRequest,
    MessageResponse
)
from auth_utils import (
    get_password_hash, authenticate_user, create_access_token,
    get_current_active_user, set_reset_token, verify_reset_token,
    reset_password, get_user_by_email, get_user_by_username,
    create_user, ACCESS_TOKEN_EXPIRE_MINUTES, verify_password
)
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Email Configuration - UPDATED
SMTP_HOST = 'smtp.gmail.com'
SMTP_PORT = 587
SMTP_USERNAME = 'pacifichopes@gmail.com'  # ← CHANGED
SMTP_PASSWORD = 'hkcwzlrwmwhjyflo'  # ← YOU NEED TO GET NEW APP PASSWORD
SMTP_FROM = 'Loan Prediction System <pacifichopes@gmail.com>'  # ← CHANGED

router = APIRouter(prefix="/auth", tags=["Authentication"])


def send_email(to_email: str, subject: str, body: str):
    """Send email using Gmail SMTP - with error handling"""
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = SMTP_FROM
        msg['To'] = to_email

        html_part = MIMEText(body, 'html')
        msg.attach(html_part)

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
            server.starttls()
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(msg)

        print(f"✅ Email sent successfully to {to_email}")
        return True
    except Exception as e:
        print(f"❌ Failed to send email to {to_email}: {e}")
        return False


@router.post("/register", response_model=UserResponse,
             status_code=status.HTTP_201_CREATED)
async def register(user_data: UserRegister, db: Session = Depends(get_db)):
    """Register a new user"""
    if get_user_by_email(db, user_data.email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )

    if get_user_by_username(db, user_data.username):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already taken"
        )

    user = create_user(
        db=db,
        email=user_data.email,
        username=user_data.username,
        password=user_data.password,
        full_name=user_data.full_name
    )

    print(f"✅ New user registered: {user.username}")
    return user


@router.post("/login", response_model=Token)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    """Login user and return access token"""
    user = authenticate_user(db, form_data.username, form_data.password)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user account"
        )

    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username},
        expires_delta=access_token_expires
    )

    print(f"✅ User logged in: {user.username}")
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(
    current_user: User = Depends(get_current_active_user)
):
    """Get current user information"""
    return current_user


@router.post("/change-password", response_model=MessageResponse)
async def change_password(
    password_data: PasswordChange,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """Change user password"""
    if not verify_password(password_data.old_password,
                           current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incorrect old password"
        )

    current_user.hashed_password = get_password_hash(password_data.new_password)
    db.commit()

    print(f"✅ Password changed for user: {current_user.username}")
    return {"message": "Password changed successfully"}


@router.post("/forgot-password", response_model=MessageResponse)
async def forgot_password(
    request: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Request password reset - Always returns success for security"""
    print(f"\n📧 Password reset requested for: {request.email}")

    user = get_user_by_email(db, request.email)

    # Always return same message (security best practice)
    response_message = "If the email exists, a reset link has been sent"

    if not user:
        print(f"⚠️  Email not found in database: {request.email}")
        return {"message": response_message}

    try:
        # Generate reset token
        reset_token = set_reset_token(db, user)
        reset_link = f"http://127.0.0.1:8000/reset-password.html?token={reset_token}"

        # Email HTML body
        email_body = f"""
        <html>
            <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
                <div style="max-width: 600px; margin: 0 auto; padding: 20px;
                            background-color: #f9f9f9; border-radius: 10px;">
                    <h2 style="color: #4F46E5;">Password Reset Request</h2>
                    <p>Hello {user.full_name or user.username},</p>
                    <p>We received a request to reset your password. Click below:</p>
                    <div style="text-align: center; margin: 30px 0;">
                        <a href="{reset_link}" style="background-color: #4F46E5;
                           color: white; padding: 12px 30px; text-decoration: none;
                           border-radius: 5px; display: inline-block;">
                           Reset Password
                        </a>
                    </div>
                    <p>Or copy and paste this link into your browser:</p>
                    <p style="background-color: #e5e7eb; padding: 10px; border-radius: 5px;
                              word-break: break-all;">{reset_link}</p>
                    <p style="color: #666; font-size: 14px;">
                       This link will expire in 60 minutes.
                    </p>
                    <p style="color: #666; font-size: 14px;">
                       If you didn't request this, ignore this email.
                    </p>
                    <hr style="border: none; border-top: 1px solid #ddd; margin: 20px 0;">
                    <p style="color: #999; font-size: 12px;">Loan Prediction System</p>
                </div>
            </body>
        </html>
        """

        # Try to send email (non-blocking)
        try:
            background_tasks.add_task(
                send_email,
                user.email,
                "Password Reset Request",
                email_body
            )
            print(f"✅ Reset email queued for: {user.email}")
        except Exception as email_error:
            print(f"⚠️  Email queue failed: {email_error}")

        # ALWAYS print link to console as backup
        print("\n" + "="*80)
        print("🔗 PASSWORD RESET LINK (Copy this if email doesn't arrive)")
        print("="*80)
        print(f"User: {user.username} ({user.email})")
        print(f"Link: {reset_link}")
        print("="*80)
        print("⚠️  Copy the link above and paste it in your browser")
        print("="*80 + "\n")

        return {"message": response_message}

    except Exception as e:
        print(f"❌ Error generating reset token: {e}")
        # Still return success message for security
        return {"message": response_message}


@router.post("/reset-password", response_model=MessageResponse)
async def reset_password_endpoint(
    request: ResetPasswordRequest,
    db: Session = Depends(get_db)
):
    """Reset password using token"""
    print(f"\n🔑 Password reset attempt with token")

    user = verify_reset_token(db, request.token)

    if not user:
        print("❌ Invalid or expired reset token")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired reset token"
        )

    try:
        reset_password(db, user, request.new_password)
        print(f"✅ Password reset successful for user: {user.username}")
        return {"message": "Password reset successfully"}

    except Exception as e:
        print(f"❌ Error resetting password: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error resetting password. Please try again."
        )