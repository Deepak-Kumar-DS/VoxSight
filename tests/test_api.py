from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'

def test_root():
    response = client.get('/')
    assert response.status_code == 200
    assert response.json()['name'] == 'VoxSight API'

def test_translation_same_language():
    response = client.post('/api/v1/translation/translate', json={
        'text': 'hello', 'source_language': 'en', 'target_language': 'en'
    })
    assert response.status_code == 200
    assert response.json()['translated_text'] == 'hello'
