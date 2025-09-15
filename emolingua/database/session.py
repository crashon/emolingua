"""
Session management for emotion analysis sessions.
"""
import sqlite3
from datetime import datetime
import json
import uuid
from typing import Dict, List, Optional

class SessionManager:
    def __init__(self, db_path: str = "sessions.db"):
        """
        Initialize session manager with SQLite database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._init_db()
        
    def _init_db(self):
        """Initialize database tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create sessions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                start_time TEXT NOT NULL,
                end_time TEXT,
                frame_count INTEGER DEFAULT 0
            )
        """)
        
        # Create frames table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                data TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            )
        """)
        
        conn.commit()
        conn.close()
        
    def create_session(self) -> str:
        """
        Create a new session.
        
        Returns:
            str: Session ID
        """
        session_id = str(uuid.uuid4())
        start_time = datetime.now().isoformat()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "INSERT INTO sessions (id, start_time) VALUES (?, ?)",
            (session_id, start_time)
        )
        
        conn.commit()
        conn.close()
        
        return session_id
        
    def end_session(self, session_id: str) -> None:
        """
        End a session.
        
        Args:
            session_id: ID of session to end
        """
        end_time = datetime.now().isoformat()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "UPDATE sessions SET end_time = ? WHERE id = ?",
            (end_time, session_id)
        )
        
        conn.commit()
        conn.close()
        
    def add_frame(self, session_id: str, frame_data: Dict) -> None:
        """
        Add a frame to a session.
        
        Args:
            session_id: Session ID
            frame_data: Frame data including emotions and metadata
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Insert frame
        cursor.execute(
            """
            INSERT INTO frames (session_id, timestamp, data)
            VALUES (?, ?, ?)
            """,
            (
                session_id,
                frame_data["timestamp"],
                json.dumps(frame_data)
            )
        )
        
        # Update frame count
        cursor.execute(
            "UPDATE sessions SET frame_count = frame_count + 1 WHERE id = ?",
            (session_id,)
        )
        
        conn.commit()
        conn.close()
        
    def get_session_data(self, session_id: str) -> Optional[Dict]:
        """
        Get all data for a session.
        
        Args:
            session_id: Session ID
            
        Returns:
            dict: Session data including all frames, or None if not found
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get session info
        cursor.execute(
            "SELECT start_time, end_time, frame_count FROM sessions WHERE id = ?",
            (session_id,)
        )
        session_row = cursor.fetchone()
        
        if not session_row:
            conn.close()
            return None
            
        # Get all frames
        cursor.execute(
            "SELECT timestamp, data FROM frames WHERE session_id = ? ORDER BY timestamp",
            (session_id,)
        )
        frames = [
            json.loads(row[1])
            for row in cursor.fetchall()
        ]
        
        conn.close()
        
        return {
            "session_id": session_id,
            "start_time": session_row[0],
            "end_time": session_row[1],
            "frame_count": session_row[2],
            "frames": frames
        }
        
    def get_recent_sessions(
        self,
        limit: int = 10,
        include_frames: bool = False
    ) -> List[Dict]:
        """
        Get recent sessions.
        
        Args:
            limit: Maximum number of sessions to return
            include_frames: Whether to include frame data
            
        Returns:
            list: Recent session data
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get recent sessions
        cursor.execute(
            """
            SELECT id, start_time, end_time, frame_count
            FROM sessions
            ORDER BY start_time DESC
            LIMIT ?
            """,
            (limit,)
        )
        
        sessions = []
        for row in cursor.fetchall():
            session = {
                "session_id": row[0],
                "start_time": row[1],
                "end_time": row[2],
                "frame_count": row[3]
            }
            
            if include_frames:
                # Get frames for session
                cursor.execute(
                    "SELECT data FROM frames WHERE session_id = ? ORDER BY timestamp",
                    (row[0],)
                )
                session["frames"] = [
                    json.loads(frame_row[0])
                    for frame_row in cursor.fetchall()
                ]
                
            sessions.append(session)
            
        conn.close()
        return sessions
        
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and all its frames.
        
        Args:
            session_id: Session ID to delete
            
        Returns:
            bool: Whether deletion was successful
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Delete frames first (foreign key constraint)
            cursor.execute(
                "DELETE FROM frames WHERE session_id = ?",
                (session_id,)
            )
            
            # Delete session
            cursor.execute(
                "DELETE FROM sessions WHERE id = ?",
                (session_id,)
            )
            
            deleted = cursor.rowcount > 0
            conn.commit()
            return deleted
            
        except sqlite3.Error:
            return False
            
        finally:
            conn.close()
            
    def cleanup_old_sessions(self, days: int = 30) -> int:
        """
        Delete sessions older than specified days.
        
        Args:
            days: Age in days after which to delete sessions
            
        Returns:
            int: Number of sessions deleted
        """
        cutoff = (
            datetime.now() - timedelta(days=days)
        ).isoformat()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Get old session IDs
            cursor.execute(
                "SELECT id FROM sessions WHERE start_time < ?",
                (cutoff,)
            )
            old_sessions = [row[0] for row in cursor.fetchall()]
            
            # Delete frames for old sessions
            cursor.execute(
                "DELETE FROM frames WHERE session_id IN ({})".format(
                    ','.join('?' * len(old_sessions))
                ),
                old_sessions
            )
            
            # Delete old sessions
            cursor.execute(
                "DELETE FROM sessions WHERE id IN ({})".format(
                    ','.join('?' * len(old_sessions))
                ),
                old_sessions
            )
            
            deleted_count = len(old_sessions)
            conn.commit()
            return deleted_count
            
        except sqlite3.Error:
            return 0
            
        finally:
            conn.close()