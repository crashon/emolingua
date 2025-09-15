"""
Main application entry point for the emotion translation system.
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, List
import json
import asyncio
from datetime import datetime, timedelta
import os
import sys

# Add the project root to Python path to allow imports
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from emolingua.fusion.adaptive_fusion import AdaptiveEmotionFusion
from emolingua.speech.processor import SpeechProcessor
from emolingua.facial.analyzer import FacialAnalyzer
from emolingua.database.session import SessionManager

app = FastAPI(
    title="EmoLingua",
    description="Real-time emotion translation system",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Root endpoint that returns API information."""
    return {
        "name": "EmoLingua API",
        "version": "0.1.0",
        "description": "Real-time emotion translation system",
        "endpoints": {
            "websocket": "/ws/emotion",
            "docs": "/docs",
            "redoc": "/redoc",
            "session_trends": "/sessions/{session_id}/trends",
            "session_summary": "/sessions/{session_id}/summary"
        }
    }

# Initialize components
fusion_engine = AdaptiveEmotionFusion()
speech_processor = SpeechProcessor()
facial_analyzer = FacialAnalyzer()
session_manager = SessionManager()

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)

manager = ConnectionManager()

@app.websocket("/ws/emotion")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    session_id = session_manager.create_session()
    
    try:
        while True:
            # Receive frame data
            data = await websocket.receive_text()
            frame_data = json.loads(data)
            
            # Process speech and facial data
            speech_results = speech_processor.process(
                frame_data.get("audio", None)
            )
            facial_results = facial_analyzer.analyze(
                frame_data.get("video", None)
            )
            
            # Fuse emotions
            fusion_result = fusion_engine.fuse_emotions(
                speech_results["emotions"],
                facial_results["emotions"],
                speech_results["confidence"],
                facial_results["confidence"]
            )
            
            # Save to session
            session_manager.add_frame(
                session_id,
                {
                    "timestamp": datetime.now().isoformat(),
                    "speech": speech_results,
                    "facial": facial_results,
                    "fusion": fusion_result
                }
            )
            
            # Send results back
            await websocket.send_json({
                "session_id": session_id,
                "timestamp": datetime.now().isoformat(),
                "emotions": fusion_result["emotions"],
                "confidence": fusion_result["confidence"],
                "context": fusion_result["context"]
            })
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        session_manager.end_session(session_id)

@app.get("/sessions/{session_id}/trends")
async def get_session_trends(session_id: str, window: int = 5):
    """Get emotion trends for a specific session."""
    trends = fusion_engine.get_emotion_trends(
        window=timedelta(minutes=window)
    )
    session_data = session_manager.get_session_data(session_id)
    
    return {
        "session_id": session_id,
        "trends": trends,
        "session_data": session_data
    }

@app.get("/sessions/{session_id}/summary")
async def get_session_summary(session_id: str):
    """Get summary statistics for a specific session."""
    session_data = session_manager.get_session_data(session_id)
    
    if not session_data:
        return {"error": "Session not found"}
        
    # Calculate summary statistics
    emotions = []
    confidences = []
    
    for frame in session_data["frames"]:
        emotions.append(frame["fusion"]["emotions"])
        confidences.append(frame["fusion"]["confidence"])
    
    # Calculate dominant emotions over time
    dominant_emotions = []
    for emotion_dict in emotions:
        dominant = max(emotion_dict.items(), key=lambda x: x[1])
        dominant_emotions.append(dominant[0])
    
    return {
        "session_id": session_id,
        "start_time": session_data["start_time"],
        "end_time": session_data.get("end_time"),
        "frame_count": len(session_data["frames"]),
        "average_confidence": sum(confidences) / len(confidences),
        "dominant_emotions": {
            emotion: dominant_emotions.count(emotion) / len(dominant_emotions)
            for emotion in set(dominant_emotions)
        }
    }

def main():
    """Run the FastAPI application using uvicorn."""
    import uvicorn
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )

if __name__ == "__main__":
    main()
