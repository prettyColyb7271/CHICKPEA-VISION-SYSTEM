#!/usr/bin/env python3
"""Simple Socket.IO server test"""

from flask import Flask, render_template_string
from flask_socketio import SocketIO, emit
import logging

# Enable logging
logging.basicConfig(level=logging.DEBUG)

app = Flask(__name__)
app.config["SECRET_KEY"] = "test"
socketio = SocketIO(app, cors_allowed_origins="*", logger=True, engineio_logger=True)

@app.route("/")
def index():
    return render_template_string("""
    <html>
    <head>
        <script src="https://cdn.jsdelivr.net/npm/socket.io-client@4.8.1/dist/socket.io.min.js"></script>
    </head>
    <body>
        <h1>Socket.IO Test</h1>
        <div id="messages"></div>
        <script>
            const socket = io();
            socket.on('connect', () => {
                console.log('Connected to server');
                document.getElementById('messages').innerHTML += '<p>Connected</p>';
            });
            socket.on('connect_error', (error) => {
                console.log('Error:', error);
                document.getElementById('messages').innerHTML += '<p>Error: ' + error + '</p>';
            });
            socket.on('response', (data) => {
                console.log('Response:', data);
                document.getElementById('messages').innerHTML += '<p>' + data.message + '</p>';
            });
            // Send a test message after 1 second
            setTimeout(() => {
                socket.emit('test', { message: 'Hello server' });
            }, 1000);
        </script>
    </body>
    </html>
    """)

@socketio.on('connect')
def handle_connect():
    print("[SERVER] Client connected!")
    emit('response', {'message': 'Server got your connection'})

@socketio.on('test')
def handle_test(data):
    print(f"[SERVER] Received test message: {data}")
    emit('response', {'message': f'Server received: {data}'})

if __name__ == "__main__":
    print("Starting Socket.IO server on http://0.0.0.0:5001")
    socketio.run(app, host="0.0.0.0", port=5001, debug=True)
