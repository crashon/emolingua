// @ts-check
const { test, expect } = require('./fixtures');

test.describe('WebSocket Communication', () => {
  test('can establish WebSocket connection', async ({ page, apiContext }) => {
    const connectionStatus = await apiContext.createWebSocket(page);
    expect(connectionStatus).toBe('connected');
  });

  test('can send and receive emotion data', async ({ page }) => {
    const result = await page.evaluate(() => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        
        ws.onopen = () => {
          ws.send(JSON.stringify({
            audio: Buffer.from('test_audio').toString('base64'),
            video: Buffer.from('test_video').toString('base64')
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

  test('handles multiple concurrent connections', async ({ page }) => {
    const numConnections = 5;
    const results = await page.evaluate((count) => {
      return Promise.all([...Array(count)].map(() => {
        return new Promise((resolve, reject) => {
          const ws = new WebSocket('ws://localhost:8000/ws/emotion');
          ws.onopen = () => {
            ws.send(JSON.stringify({
              audio: Buffer.from('test_audio').toString('base64'),
              video: Buffer.from('test_video').toString('base64')
            }));
          };
          
          ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            ws.close();
            resolve(data);
          };
          
          ws.onerror = (error) => reject(error);
        });
      }));
    }, numConnections);
    
    expect(results).toHaveLength(numConnections);
    results.forEach(result => {
      expect(result).toHaveProperty('session_id');
      expect(result).toHaveProperty('emotions');
    });
  });

  test('handles connection errors gracefully', async ({ page }) => {
    const errorResult = await page.evaluate(() => {
      return new Promise((resolve) => {
        const ws = new WebSocket('ws://localhost:8000/invalid');
        ws.onerror = () => resolve('error_occurred');
      });
    });
    
    expect(errorResult).toBe('error_occurred');
  });

  test('maintains WebSocket connection for extended period', async ({ page }) => {
    test.setTimeout(30000); // 30 seconds timeout
    
    const result = await page.evaluate(() => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        const results = [];
        let messageCount = 0;
        
        ws.onopen = () => {
          // Send data every second for 5 seconds
          const interval = setInterval(() => {
            ws.send(JSON.stringify({
              audio: Buffer.from('test_audio').toString('base64'),
              video: Buffer.from('test_video').toString('base64')
            }));
          }, 1000);
          
          // Stop after 5 messages
          setTimeout(() => {
            clearInterval(interval);
            ws.close();
            resolve(results);
          }, 5000);
        };
        
        ws.onmessage = (event) => {
          results.push(JSON.parse(event.data));
          messageCount++;
        };
        
        ws.onerror = (error) => reject(error);
      });
    });
    
    expect(result.length).toBeGreaterThanOrEqual(3); // Should receive at least 3 messages
    result.forEach(data => {
      expect(data).toHaveProperty('emotions');
      expect(data).toHaveProperty('confidence');
    });
  });
});