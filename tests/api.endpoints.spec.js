// @ts-check
const { test, expect } = require('./fixtures');

test.describe('API Endpoints', () => {
  test('root endpoint returns correct API information', async ({ request }) => {
    const response = await request.get('http://localhost:8000/');
    expect(response.ok()).toBeTruthy();
    
    const data = await response.json();
    expect(data).toMatchObject({
      name: 'EmoLingua API',
      version: '0.1.0',
      description: expect.any(String),
      endpoints: {
        websocket: '/ws/emotion',
        docs: '/docs',
        redoc: '/redoc',
        session_trends: '/sessions/{session_id}/trends',
        session_summary: '/sessions/{session_id}/summary'
      }
    });
  });

  test('documentation endpoints are accessible', async ({ request }) => {
    // OpenAPI 문서 접근 가능 확인
    const docsResponse = await request.get('http://localhost:8000/docs');
    expect(docsResponse.ok()).toBeTruthy();
    
    const redocResponse = await request.get('http://localhost:8000/redoc');
    expect(redocResponse.ok()).toBeTruthy();
  });

  test('non-existent endpoint returns 404', async ({ request }) => {
    const response = await request.get('http://localhost:8000/non-existent');
    expect(response.status()).toBe(404);
  });

  test('CORS headers are properly set', async ({ request }) => {
    const response = await request.get('http://localhost:8000/', {
      headers: {
        'Origin': 'http://example.com'
      }
    });
    
    const headers = response.headers();
    expect(headers['access-control-allow-origin']).toBe('*');
    expect(headers['access-control-allow-credentials']).toBe('true');
  });
});