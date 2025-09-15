# EmoLingua Playwright 테스트 가이드

## 1. 환경 설정

### 1.1 필요한 도구 설치
```bash
# Node.js 및 npm이 설치되어 있어야 합니다
npm init playwright@latest
npm install @playwright/test
```

### 1.2 테스트 실행
```bash
# 모든 테스트 실행
npx playwright test

# 특정 테스트 파일 실행
npx playwright test tests/api.spec.js

# UI 모드로 테스트 실행
npx playwright test --ui
```

## 2. 테스트 구조

### 2.1 API 테스트 (api.spec.js)
- 루트 엔드포인트 테스트
- WebSocket 연결 테스트
- 실시간 감정 분석 테스트
- 세션 관리 API 테스트

### 2.2 성능 테스트 (performance.spec.js)
- 응답 시간 측정
- 동시 접속 처리
- 메모리 사용량 모니터링

### 2.3 데이터 정확도 테스트 (accuracy.spec.js)
- 음성 감정 인식 정확도
- 얼굴 감정 인식 정확도
- 융합 결과 신뢰도

## 3. 테스트 데이터 준비

### 3.1 테스트 데이터 위치
```
tests/
  ├── data/
  │   ├── audio/
  │   │   ├── happy/
  │   │   ├── sad/
  │   │   └── ...
  │   └── video/
  │       ├── happy/
  │       ├── sad/
  │       └── ...
  └── fixtures/
      └── test_data.json
```

### 3.2 테스트 데이터 생성
```javascript
// tests/helpers/data_generator.js
async function generateTestData() {
  // 테스트 데이터 생성 로직
}
```

## 4. CI/CD 통합

### 4.1 GitHub Actions 설정
```yaml
name: Playwright Tests
on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - uses: actions/setup-node@v2
    - name: Install dependencies
      run: npm ci
    - name: Install Playwright
      run: npx playwright install
    - name: Run Playwright tests
      run: npx playwright test
```

## 5. 테스트 리포트

### 5.1 HTML 리포트 생성
```bash
npx playwright test --reporter=html
```

### 5.2 결과 분석
- test-results/ 디렉토리에서 결과 확인
- 스크린샷 및 비디오 녹화 확인
- 성능 메트릭스 분석

## 6. 디버깅

### 6.1 디버그 모드
```bash
# 디버그 모드로 테스트 실행
PWDEBUG=1 npx playwright test

# 특정 테스트 디버깅
npx playwright test --debug tests/api.spec.js
```

### 6.2 트레이스 뷰어
```bash
# 트레이스 기록
npx playwright test --trace on

# 트레이스 뷰어 실행
npx playwright show-trace test-results/trace.zip
```