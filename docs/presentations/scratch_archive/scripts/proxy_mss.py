import socket, threading, sys

def forward(src, dst):
    try:
        while True:
            data = src.recv(4096)
            if not data: break
            dst.sendall(data)
    except:
        pass
    finally:
        src.close()
        dst.close()

def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('127.0.0.1', 2222))
    server.listen(1)
    
    print("MSS Clamping Proxy listening on 127.0.0.1:2222...")
    
    while True:
        client, addr = server.accept()
        remote = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        
        # Clamp MSS to 1100 to prevent MTU black hole drops
        # IPPROTO_TCP = 6, TCP_MAXSEG = 2 (on Windows and Linux)
        try:
            remote.setsockopt(socket.IPPROTO_TCP, 2, 1100)
        except Exception as e:
            print("Failed to set TCP_MAXSEG:", e)
            
        try:
            remote.connect(('100.121.224.32', 22))
            threading.Thread(target=forward, args=(client, remote), daemon=True).start()
            threading.Thread(target=forward, args=(remote, client), daemon=True).start()
        except Exception as e:
            print("Failed to connect:", e)
            client.close()

if __name__ == "__main__":
    main()
