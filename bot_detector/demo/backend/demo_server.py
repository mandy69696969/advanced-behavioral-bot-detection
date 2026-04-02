import http.server
import socketserver
import os
import sys

PORT = 8080
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=os.path.join(DIRECTORY, "..", "frontend"), **kwargs)

    def end_headers(self):
        # Enable CORS for local dev
        self.send_header('Access-Control-Allow-Origin', '*')
        super().end_headers()

def run():
    print(f"=== Bot Detector Demo Server ===")
    print(f"Serving at: http://127.0.0.1:{PORT}")
    print(f"Directory: {DIRECTORY}/frontend")
    
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down demo server.")
            httpd.server_close()

if __name__ == "__main__":
    run()
