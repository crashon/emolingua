# EmoLingua 기능 정의서

## 1. 핵심 기능

### 1.1 실시간 감정 분석 (WebSocket: /ws/emotion)
- **기능 설명**: 실시간으로 음성과 표정을 분석하여 감정 상태를 판단
- **입력 데이터**:
  ```json
  {
    "audio": "base64_encoded_audio_data",
    "video": "base64_encoded_video_frame"
  }
  ```
- **출력 데이터**:
  ```json
  {
    "session_id": "uuid_string",
    "timestamp": "ISO_datetime_string",
    "emotions": {
      "happy": 0.7,
      "sad": 0.1,
      "angry": 0.05,
      "anxious": 0.05,
      "surprised": 0.05,
      "neutral": 0.05
    },
    "confidence": 0.85,
    "context": {
      "stability": 0.9,
      "agreement": 0.8,
      "confidence_trends": {
        "mean": 0.85,
        "std": 0.05,
        "trend": 0.01
      }
    }
  }
  ```

### 1.2 음성 감정 인식 (Speech Emotion Recognition)
- **주요 기능**:
  - 실시간 음성 스트림 처리
  - 음성 특성 추출 (MFCC, 피치, 에너지 등)
  - CNN-LSTM 모델을 통한 감정 분류
- **지원 감정**: happy, sad, angry, anxious, surprised, neutral
- **신뢰도 점수**: 0.0 ~ 1.0

### 1.3 얼굴 감정 인식 (Facial Emotion Recognition)
- **주요 기능**:
  - 실시간 얼굴 랜드마크 추적
  - 표정 특성 추출
  - 기하학적 특성 기반 감정 분석
- **지원 감정**: happy, sad, angry, anxious, surprised, neutral
- **신뢰도 점수**: 0.0 ~ 1.0

### 1.4 적응형 감정 융합 (Adaptive Emotion Fusion)
- **주요 기능**:
  - 동적 가중치 조정
  - 시간적 평활화
  - 컨텍스트 인식 분석
- **융합 요소**:
  - 모달리티 신뢰도
  - 감정 안정성
  - 모달리티 일치도
  - 시간적 일관성

### 1.5 세션 관리 (Session Management)
- **세션 트렌드 분석** (GET /sessions/{session_id}/trends)
  ```json
  {
    "session_id": "uuid_string",
    "trends": {
      "emotions": {
        "happy": {
          "mean": 0.6,
          "std": 0.1,
          "trend": 0.02
        },
        // ... other emotions
      },
      "confidence": {
        "mean": 0.85,
        "trend": 0.01
      },
      "stability": 0.9,
      "modality_agreement": 0.85
    }
  }
  ```

- **세션 요약 통계** (GET /sessions/{session_id}/summary)
  ```json
  {
    "session_id": "uuid_string",
    "start_time": "ISO_datetime_string",
    "end_time": "ISO_datetime_string",
    "frame_count": 1200,
    "average_confidence": 0.85,
    "dominant_emotions": {
      "happy": 0.6,
      "neutral": 0.3,
      "surprised": 0.1
    }
  }
  ```

## 2. 데이터베이스 스키마

### 2.1 Sessions 테이블
```sql
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    start_time TEXT NOT NULL,
    end_time TEXT,
    frame_count INTEGER DEFAULT 0
)
```

### 2.2 Frames 테이블
```sql
CREATE TABLE frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    data TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id)
)
```

## 3. 성능 요구사항

### 3.1 실시간 처리
- 프레임 처리 지연시간: < 100ms
- 웹소켓 응답 시간: < 50ms
- 최대 동시 접속자: 100명

### 3.2 정확도 요구사항
- 감정 분류 정확도: > 85%
- 신뢰도 점수 정확도: > 90%
- 모달리티 일치율: > 80%

### 3.3 확장성
- 세션 데이터 보관 기간: 30일
- 최대 세션 저장 용량: 10GB/사용자
- 프레임 처리 속도: 30fps