// @ts-check
const { test: base, expect } = require('@playwright/test');
const path = require('path');

// 테스트에서 사용할 커스텀 fixtures 정의
const test = base.extend({
  // API 컨텍스트 fixture
  apiContext: async ({ request }, use) => {
    const context = {
      baseURL: 'http://localhost:8000',
      request,
      // 테스트용 더미 데이터 생성 함수
      generateTestAudio: () => Buffer.from('dummy_audio_data').toString('base64'),
      generateTestVideo: () => Buffer.from('dummy_video_data').toString('base64'),
      // WebSocket 헬퍼 함수
      createWebSocket: async (page) => {
        return await page.evaluate(() => {
          return new Promise((resolve, reject) => {
            const ws = new WebSocket('ws://localhost:8000/ws/emotion');
            ws.onopen = () => resolve('connected');
            ws.onerror = (error) => reject(error);
          });
        });
      },
      // 감정 데이터 검증 함수
      validateEmotionData: (data) => {
        expect(data).toHaveProperty('emotions');
        expect(data.emotions).toHaveProperty('happy');
        expect(data.emotions).toHaveProperty('sad');
        expect(data.emotions).toHaveProperty('angry');
        expect(data.emotions).toHaveProperty('anxious');
        expect(data.emotions).toHaveProperty('surprised');
        expect(data.emotions).toHaveProperty('neutral');
        
        // 감정 값들의 합이 약 1이 되어야 함
        const sum = Object.values(data.emotions).reduce((a, b) => a + b, 0);
        expect(sum).toBeCloseTo(1, 2);
        
        // 신뢰도 점수 검증
        expect(data).toHaveProperty('confidence');
        expect(data.confidence).toBeGreaterThan(0);
        expect(data.confidence).toBeLessThanOrEqual(1);
      }
    };
    await use(context);
  },
  
  // 세션 관리 fixture
  sessionContext: async ({ request }, use) => {
    const context = {
      // 새 세션 생성
      createSession: async () => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        return new Promise((resolve) => {
          ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            ws.close();
            resolve(data.session_id);
          };
          ws.onopen = () => {
            ws.send(JSON.stringify({
              audio: Buffer.from('test_audio').toString('base64'),
              video: Buffer.from('test_video').toString('base64')
            }));
          };
        });
      },
      
      // 세션 데이터 검증
      validateSessionData: (data) => {
        expect(data).toHaveProperty('session_id');
        expect(data).toHaveProperty('start_time');
        expect(data).toHaveProperty('frame_count');
        if (data.end_time) {
          expect(new Date(data.end_time)).toBeInstanceOf(Date);
        }
      }
    };
    await use(context);
  }
});

module.exports = { test, expect };