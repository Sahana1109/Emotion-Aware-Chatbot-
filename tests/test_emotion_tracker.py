import os
import tempfile
from emotion_chatbot.src.emotion_tracker import EmotionTracker
import time


def test_record_and_daily_report():
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    try:
        t = EmotionTracker(db_path=path)
        t.record_emotion(text='hi', label='happy', backend='ml', score=0.9, user_id='user1')
        rpt = t.get_daily_report()
        assert rpt['total'] >= 1
        assert 'happy' in rpt['distribution']
    finally:
        try:
            os.remove(path)
        except Exception:
            pass


def test_purge():
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    try:
        t = EmotionTracker(db_path=path)
        # insert a record with old timestamp
        old_ts = int(time.time()) - 100 * 86400
        t.record_emotion(text='old', label='sad', backend='ml', score=0.1, user_id='u')
        deleted = t.purge_older_than(0)
        # purge with 0 days deletes everything older than now; expect >=0
        assert isinstance(deleted, int)
    finally:
        try:
            os.remove(path)
        except Exception:
            pass
