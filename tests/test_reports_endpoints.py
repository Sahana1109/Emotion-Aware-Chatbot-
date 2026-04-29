import os
import tempfile
import json
from emotion_chatbot.src import main as appmod


def test_reports_ui_and_purge():
    app = appmod.app
    client = app.test_client()

    # GET reports UI
    r = client.get('/reports')
    assert r.status_code == 200

    # Purge with invalid payload
    r = client.post('/reports/purge', json={})
    assert r.status_code == 400
