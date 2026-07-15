import socketio
import time

sio = socketio.Client()

@sio.event
def connect():
    print('Connected to server')
    time.sleep(0.5)
    sio.emit('terminal_command', {'command': 'model Gemini', 'model': 'Gemini'})
    print('Sent model change command to Gemini')

@sio.event
def metrics_update(data):
    print(f'Received metrics_update: model={data.get("model")}, accuracy={data["metrics"]["accuracy"]:.2f}%')
    print(f'Sample results count: {len(data.get("examples", []))}')

@sio.event    
def disconnect():
    print('Disconnected')

try:
    sio.connect('http://127.0.0.1:5000', wait_timeout=10)
    time.sleep(3)
    sio.disconnect()
except Exception as e:
    print(f'Error: {e}')
    import traceback
    traceback.print_exc()
