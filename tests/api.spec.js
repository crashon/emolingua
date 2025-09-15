// @ts-check
const { test, expect } = require('@playwright/test');

test.describe('EmoLingua API Tests', () => {
  test.beforeEach(async ({ page }) => {
    // API 서버가 실행 중인지 확인
    await page.goto('http://localhost:8000');
  });

  test('should return API information at root endpoint', async ({ page }) => {
    const response = await page.goto('http://localhost:8000/');
    const data = await response.json();
    
    expect(data.name).toBe('EmoLingua API');
    expect(data.version).toBe('0.1.0');
    expect(data.endpoints).toHaveProperty('websocket');
    expect(data.endpoints).toHaveProperty('docs');
    expect(data.endpoints).toHaveProperty('session_trends');
    expect(data.endpoints).toHaveProperty('session_summary');
  });

  test('should connect to WebSocket endpoint', async ({ page }) => {
    // WebSocket 연결 테스트
    const ws = await page.evaluate(() => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        ws.onopen = () => resolve('connected');
        ws.onerror = (error) => reject(error);
      });
    });
    
    expect(ws).toBe('connected');
  });

  test('should process emotion data through WebSocket', async ({ page }) => {
    // 테스트 데이터 전송 및 응답 검증
    const result = await page.evaluate(() => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        
        ws.onopen = () => {
          ws.send(JSON.stringify({
            audio: "base64_test_audio",
            video: "base64_test_video"
          }));
        };
        
        ws.onmessage = (event) => {
          const data = JSON.parse(event.data);
          ws.close();
          resolve(data);
        };
        
        ws.onerror = (error) => reject(error);
      });
    });
    
    expect(result).toHaveProperty('session_id');
    expect(result).toHaveProperty('timestamp');
    expect(result).toHaveProperty('emotions');
    expect(result).toHaveProperty('confidence');
    expect(result).toHaveProperty('context');
  });

  test('should retrieve session trends', async ({ request }) => {
    // 세션 트렌드 조회 테스트
    const session_id = 'test-session-id'; // 실제 테스트에서는 동적으로 생성
    const response = await request.get(`http://localhost:8000/sessions/${session_id}/trends`);
    const data = await response.json();
    
    expect(response.ok()).toBeTruthy();
    expect(data).toHaveProperty('session_id');
    expect(data).toHaveProperty('trends');
  });

  test('should retrieve session summary', async ({ request }) => {
    // 세션 요약 조회 테스트
    const session_id = 'test-session-id'; // 실제 테스트에서는 동적으로 생성
    const response = await request.get(`http://localhost:8000/sessions/${session_id}/summary`);
    const data = await response.json();
    
    expect(response.ok()).toBeTruthy();
    expect(data).toHaveProperty('session_id');
    expect(data).toHaveProperty('start_time');
    expect(data).toHaveProperty('frame_count');
    expect(data).toHaveProperty('average_confidence');
    expect(data).toHaveProperty('dominant_emotions');
  });
});