# EmoLingua 테스트 계획서

## 1. 테스트 범위

### 1.1 API 엔드포인트 테스트
- WebSocket 연결 및 실시간 데이터 처리
- 세션 관리 API
- 에러 처리 및 예외 상황

### 1.2 기능 테스트
- 음성 감정 인식
- 얼굴 감정 인식
- 감정 융합 엔진
- 세션 데이터 저장 및 조회

### 1.3 성능 테스트
- 실시간 처리 지연시간
- 동시 접속 처리
- 데이터베이스 성능

## 2. 테스트 시나리오

### 2.1 WebSocket 테스트
- 연결 설정/해제
- 실시간 데이터 스트리밍
- 네트워크 오류 복구
- 재연결 처리

### 2.2 세션 관리 테스트
- 세션 생성
- 프레임 데이터 저장
- 트렌드 분석 조회
- 세션 요약 통계

### 2.3 감정 분석 테스트
- 개별 모달리티 정확도
- 융합 결과 신뢰도
- 시간적 일관성
- 컨텍스트 인식

## 3. 테스트 데이터

### 3.1 음성 테스트 데이터
- 기쁨: laugh.wav, happy_talk.wav
- 슬픔: cry.wav, sad_talk.wav
- 화남: angry_shout.wav, irritated_talk.wav
- 불안: nervous_talk.wav, anxious_breathing.wav
- 놀람: surprise_gasp.wav, shocked_voice.wav
- 중립: normal_talk.wav, casual_conversation.wav

### 3.2 얼굴 테스트 데이터
- 기쁨: smile.jpg, laugh.jpg
- 슬픔: cry.jpg, sad_face.jpg
- 화남: angry_face.jpg, frown.jpg
- 불안: worried_face.jpg, nervous_face.jpg
- 놀람: surprised_face.jpg, shocked_face.jpg
- 중립: neutral_face.jpg, casual_face.jpg

## 4. 성공 기준

### 4.1 기능 테스트
- 모든 API 엔드포인트 정상 작동
- 에러 처리 정상 동작
- 데이터 정합성 유지

### 4.2 성능 테스트
- 실시간 처리 지연시간 < 100ms
- 웹소켓 응답 시간 < 50ms
- 동시 접속 100명 처리 가능

### 4.3 정확도 테스트
- 감정 분류 정확도 > 85%
- 신뢰도 점수 정확도 > 90%
- 모달리티 일치율 > 80%