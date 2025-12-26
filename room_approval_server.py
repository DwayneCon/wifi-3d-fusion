#!/usr/bin/env python3
"""
Room Approval Server
Simple HTTP server to handle room approval/rejection requests
"""

import json
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse
import threading
import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class RoomApprovalHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        """Handle GET requests"""
        if self.path == '/rooms':
            self.serve_rooms()
        elif self.path.endswith('.html'):
            self.serve_file()
        elif self.path.endswith('.json'):
            self.serve_file()
        else:
            self.send_error(404)

    def do_POST(self):
        """Handle POST requests for room approval"""
        if self.path == '/approve_room':
            self.handle_room_approval()
        else:
            self.send_error(404)

    def do_OPTIONS(self):
        """Handle CORS preflight requests"""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def serve_rooms(self):
        """Serve current room data"""
        try:
            with open('house_layout_calibrated.json', 'r') as f:
                data = json.load(f)
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(data, indent=2).encode())
            
        except FileNotFoundError:
            self.send_error(404, "Room data not found")
        except Exception as e:
            logger.error(f"Error serving rooms: {e}")
            self.send_error(500, str(e))

    def serve_file(self):
        """Serve static files"""
        try:
            filename = self.path.lstrip('/')
            content_types = {
                '.html': 'text/html',
                '.json': 'application/json',
                '.js': 'application/javascript',
                '.css': 'text/css'
            }
            
            # Determine content type
            content_type = 'text/plain'
            for ext, ct in content_types.items():
                if filename.endswith(ext):
                    content_type = ct
                    break
            
            with open(filename, 'r') as f:
                content = f.read()
            
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(content.encode())
            
        except FileNotFoundError:
            self.send_error(404, f"File {filename} not found")
        except Exception as e:
            logger.error(f"Error serving file {filename}: {e}")
            self.send_error(500, str(e))

    def handle_room_approval(self):
        """Handle room approval/rejection requests"""
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode())
            
            room_id = data.get('room_id')
            status = data.get('status')
            
            if not room_id or status not in ['approved', 'rejected', 'pending']:
                self.send_error(400, "Invalid room_id or status")
                return
            
            # Load current room data
            with open('house_layout_calibrated.json', 'r') as f:
                room_data = json.load(f)
            
            # Find and update the room
            room_found = False
            for room in room_data.get('rooms', []):
                if room.get('room_id') == room_id:
                    room['approval_status'] = status
                    room_found = True
                    logger.info(f"Updated room {room_id} status to {status}")
                    break
            
            if not room_found:
                self.send_error(404, f"Room {room_id} not found")
                return
            
            # Save updated data
            with open('house_layout_calibrated.json', 'w') as f:
                json.dump(room_data, f, indent=2)
            
            # Send success response
            response = {
                'success': True,
                'message': f'Room {room_id} status updated to {status}',
                'room_id': room_id,
                'status': status
            }
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
            
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON data")
        except FileNotFoundError:
            self.send_error(404, "Room data file not found")
        except Exception as e:
            logger.error(f"Error handling room approval: {e}")
            self.send_error(500, str(e))

    def log_message(self, format, *args):
        """Override to use our logger"""
        logger.info(f"{self.address_string()} - {format % args}")

def start_approval_server(port=8080):
    """Start the room approval server"""
    server_address = ('', port)
    httpd = HTTPServer(server_address, RoomApprovalHandler)
    
    logger.info(f"Room Approval Server started on port {port}")
    logger.info(f"Access the interface at: http://localhost:{port}/room_approval.html")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Server stopped")
        httpd.server_close()

if __name__ == '__main__':
    start_approval_server()