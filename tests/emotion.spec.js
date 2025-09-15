// @ts-check
const { test, expect } = require('./fixtures');

test.describe('Emotion Analysis', () => {
  test('speech emotion recognition provides valid results', async ({ page, apiContext }) => {
    const result = await page.evaluate(() => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        ws.onopen = () => {
          // 오디오 데이터만 전송
          ws.send(JSON.stringify({
            audio: Buffer.from('test_audio').toString('base64'),
            video: null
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
    
    apiContext.validateEmotionData(result);
  });

  test('facial emotion recognition provides valid results', async ({ page, apiContext }) => {
    const result = await page.evaluate(() => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        ws.onopen = () => {
          // 비디오 데이터만 전송
          ws.send(JSON.stringify({
            audio: null,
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
    
    apiContext.validateEmotionData(result);
  });

  test('fusion provides consistent results', async ({ page, apiContext }) => {
    const results = [];
    
    // 여러 번 감정 분석 실행
    for (let i = 0; i < 5; i++) {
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
      
      results.push(result);
    }
    
    // 결과의 일관성 검증
    const emotions = results.map(r => r.emotions);
    const dominantEmotions = emotions.map(e => 
      Object.entries(e).reduce((a, b) => a[1] > b[1] ? a : b)[0]
    );
    
    // 지배적인 감정이 일관되게 나타나는지 확인
    const uniqueDominantEmotions = new Set(dominantEmotions);
    expect(uniqueDominantEmotions.size).toBeLessThanOrEqual(2);
    
    // 신뢰도 점수의 일관성 확인
    const confidences = results.map(r => r.confidence);
    const confidenceStd = standardDeviation(confidences);
    expect(confidenceStd).toBeLessThan(0.2);
  });

  test('handles missing or invalid input gracefully', async ({ page }) => {
    const result = await page.evaluate(() => {
      return new Promise((resolve, reject) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        ws.onopen = () => {
          // 빈 데이터 전송
          ws.send(JSON.stringify({
            audio: null,
            video: null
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
    
    // 빈 입력에 대해서도 유효한 결과 반환
    expect(result).toHaveProperty('emotions');
    expect(result).toHaveProperty('confidence');
    expect(result.confidence).toBeLessThan(0.5); // 낮은 신뢰도 점수
  });

  test('emotion trends show temporal consistency', async ({ page, sessionContext }) => {
    const sessionId = await sessionContext.createSession();
    
    // 여러 프레임 전송
    await page.evaluate((sid) => {
      return new Promise((resolve) => {
        const ws = new WebSocket('ws://localhost:8000/ws/emotion');
        let count = 0;
        
        ws.onopen = () => {
          const interval = setInterval(() => {
            ws.send(JSON.stringify({
              session_id: sid,
              audio: Buffer.from('test_audio').toString('base64'),
              video: Buffer.from('test_video').toString('base64')
            }));
            count++;
            
            if (count >= 5) {
              clearInterval(interval);
              ws.close();
              resolve();
            }
          }, 100);
        };
      });
    }, sessionId);
    
    // 트렌드 데이터 조회
    const response = await page.request.get(`http://localhost:8000/sessions/${sessionId}/trends`);
    const trends = await response.json();
    
    // 감정 변화가 급격하지 않은지 확인
    Object.values(trends.trends.emotions).forEach((emotionData) => {
      expect(emotionData.std).toBeLessThan(0.3);
    });
  });
});

// 표준편차 계산 헬퍼 함수
function standardDeviation(values) {
  const mean = values.reduce((a, b) => a + b) / values.length;
  const squareDiffs = values.map(value => Math.pow(value - mean, 2));
  const avgSquareDiff = squareDiffs.reduce((a, b) => a + b) / squareDiffs.length;
  return Math.sqrt(avgSquareDiff);
}