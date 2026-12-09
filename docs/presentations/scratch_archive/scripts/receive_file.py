from http.server import BaseHTTPRequestHandler, HTTPServer
import os

class FileUploadHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)
        
        filename = self.path.lstrip('/')
        if not filename:
            filename = 'uploaded_file.bin'
            
        with open(filename, 'wb') as f:
            f.write(post_data)
            
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"File received\n")
        print(f"Received file: {filename}")

server = HTTPServer(('0.0.0.0', 8080), FileUploadHandler)
print("Listening for file uploads on port 8080...")
server.serve_forever()
