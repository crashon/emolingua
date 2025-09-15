// @ts-check
const { test, expect } = require('./fixtures');

test.describe('Performance Tests', () => {
  test.setTimeout(60000); // 성능 테스트를 위해 타임아웃 연장
  
  test('handles high frequency WebSocket messages', async ({ page }) => {
    const messageCount = 100;
    const results = [];
    const timings = [];
    
    await page.evaluate(async (count) => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        let sent = 0;
        let received = 0;
        
        ws.onopen = () => {
          const sendInterval = setInterval(() => {
            const startTime = performance.now();
            ws.send(JSON.stringify({
              timestamp: startTime,
              audio: Buffer.from('test_audio').toString('base64'),
              video: Buffer.from('test_video').toString('base64')
            }));
            sent++;
            
            if (sent >= count) {
              clearInterval(sendInterval);
            }
          }, 50); // 50ms 간격으로 메시지 전송
        };
        
        ws.onmessage = (event) => {
          const endTime = performance.now();
          const data = JSON.parse(event.data);
          const latency = endTime - data.timestamp;
          
          window.performance_results = window.performance_results || [];
          window.performance_results.push({
            data,
            latency
          });
          
          received++;
          if (received >= count) {
            ws.close();
            resolve(window.performance_results);
          }
        };
        
        ws.onerror = (error) => reject(error);
      });
    }, messageCount);
    
    // 성능 메트릭 계산
    const latencies = results.map(r => r.latency);
    const avgLatency = latencies.reduce((a, b) => a + b) / latencies.length;
    const maxLatency = Math.max(...latencies);
    
    // 성능 요구사항 검증
    expect(avgLatency).toBeLessThan(100); // 평균 지연시간 100ms 미만
    expect(maxLatency).toBeLessThan(200); // 최대 지연시간 200ms 미만
  });

  test('handles concurrent WebSocket connections', async ({ page }) => {
    const connectionCount = 50;
    const startTime = Date.now();
    
    // 동시에 여러 연결 생성
    const connections = await page.evaluate((count) => {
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
    }, connectionCount);
    
    const endTime = Date.now();
    const totalTime = endTime - startTime;
    
    // 성능 검증
    expect(connections.length).toBe(connectionCount);
    expect(totalTime).toBeLessThan(5000); // 5초 이내 완료
    
    // 모든 응답이 유효한지 확인
    connections.forEach(result => {
      expect(result).toHaveProperty('emotions');
      expect(result).toHaveProperty('confidence');
    });
  });

  test('database operations are performant', async ({ request, sessionContext }) => {
    const sessionId = await sessionContext.createSession();
    
    // 연속적인 데이터베이스 조회 성능 측정
    const startTime = Date.now();
    const queryCount = 50;
    
    for (let i = 0; i < queryCount; i++) {
      const response = await request.get(`http://localhost:8000/sessions/${sessionId}/summary`);
      expect(response.ok()).toBeTruthy();
    }
    
    const endTime = Date.now();
    const avgQueryTime = (endTime - startTime) / queryCount;
    
    expect(avgQueryTime).toBeLessThan(50); // 평균 쿼리 시간 50ms 미만
  });

  test('memory usage remains stable', async ({ page }) => {
    const iterations = 10;
    const memoryData = [];
    
    for (let i = 0; i < iterations; i++) {
      // 메모리 사용량 측정
      const memory = await page.evaluate(() => {
        return performance.memory ? {
          usedJSHeapSize: performance.memory.usedJSHeapSize,
          totalJSHeapSize: performance.memory.totalJSHeapSize
        } : null;
      });
      
      if (memory) {
        memoryData.push(memory.usedJSHeapSize);
      }
      
      // 부하 생성
      await page.evaluate(() => {
        return new Promise((resolve) => {
          const ws = new WebSocket('ws://localhost:8000/ws/emotion');
          ws.onopen = () => {
            for (let j = 0; j < 10; j++) {
              ws.send(JSON.stringify({
                audio: Buffer.from('test_audio').toString('base64'),
                video: Buffer.from('test_video').toString('base64')
              }));
            }
            setTimeout(() => {
              ws.close();
              resolve();
            }, 1000);
          };
        });
      });
    }
    
    if (memoryData.length > 0) {
      const memoryIncrease = (memoryData[memoryData.length - 1] - memoryData[0]) / memoryData[0];
      expect(memoryIncrease).toBeLessThan(0.5); // 메모리 증가율 50% 미만
    }
  });
});