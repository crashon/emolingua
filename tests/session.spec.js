// @ts-check
const { test, expect } = require('./fixtures');

test.describe('Session Management', () => {
  /** @type {string} */
  let sessionId;

  test.beforeEach(async ({ sessionContext }) => {
    // 각 테스트 전에 새 세션 생성
    sessionId = await sessionContext.createSession();
  });

  test('can create new session', async ({ sessionContext }) => {
    expect(sessionId).toBeDefined();
    expect(typeof sessionId).toBe('string');
  });

  test('can retrieve session trends', async ({ request }) => {
    const response = await request.get(`http://localhost:8000/sessions/${sessionId}/trends`);
    expect(response.ok()).toBeTruthy();
    
    const data = await response.json();
    expect(data).toHaveProperty('session_id', sessionId);
    expect(data).toHaveProperty('trends');
    expect(data.trends).toHaveProperty('emotions');
    expect(data.trends).toHaveProperty('confidence');
  });

  test('can retrieve session summary', async ({ request }) => {
    const response = await request.get(`http://localhost:8000/sessions/${sessionId}/summary`);
    expect(response.ok()).toBeTruthy();
    
    const data = await response.json();
    expect(data).toHaveProperty('session_id', sessionId);
    expect(data).toHaveProperty('start_time');
    expect(data).toHaveProperty('frame_count');
    expect(data).toHaveProperty('average_confidence');
    expect(data).toHaveProperty('dominant_emotions');
  });

  test('handles non-existent session gracefully', async ({ request }) => {
    const fakeSessionId = '00000000-0000-0000-0000-000000000000';
    const response = await request.get(`http://localhost:8000/sessions/${fakeSessionId}/summary`);
    expect(response.ok()).toBeTruthy();
    
    const data = await response.json();
    expect(data).toHaveProperty('error', 'Session not found');
  });

  test('session data is persistent across connections', async ({ page }) => {
    // 첫 번째 연결에서 데이터 전송
    await page.evaluate((sid) => {
      return new Promise((resolve) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        ws.onopen = () => {
          ws.send(JSON.stringify({
            session_id: sid,
            audio: Buffer.from('test_audio').toString('base64'),
            video: Buffer.from('test_video').toString('base64')
          }));
        };
        ws.onmessage = () => {
          ws.close();
          resolve();
        };
      });
    }, sessionId);

    // 세션 데이터 확인
    const response = await page.request.get(`http://localhost:8000/sessions/${sessionId}/summary`);
    const data = await response.json();
    expect(data.frame_count).toBeGreaterThan(0);
  });

  test('can handle multiple sessions concurrently', async ({ sessionContext, request }) => {
    // 여러 세션 생성
    const sessionIds = await Promise.all([
      sessionContext.createSession(),
      sessionContext.createSession(),
      sessionContext.createSession()
    ]);

    // 각 세션의 요약 데이터 조회
    const summaries = await Promise.all(
      sessionIds.map(sid => 
        request.get(`http://localhost:8000/sessions/${sid}/summary`)
          .then(r => r.json())
      )
    );

    // 각 세션이 독립적으로 동작하는지 확인
    const uniqueSessionIds = new Set(summaries.map(s => s.session_id));
    expect(uniqueSessionIds.size).toBe(sessionIds.length);

    // 각 세션의 데이터가 올바른지 확인
    summaries.forEach(summary => {
      expect(summary).toHaveProperty('start_time');
      expect(summary).toHaveProperty('frame_count');
      expect(summary.frame_count).toBeGreaterThanOrEqual(0);
    });
  });
});