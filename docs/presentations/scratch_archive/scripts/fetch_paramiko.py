import paramiko
import os

def fetch_files():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print("Connecting via Paramiko...")
    try:
        ssh.connect('100.121.224.32', username='niconicoluarte', key_filename=os.path.expanduser('~\\.ssh\\id_ed25519'))
        print("Connected! Opening SFTP...")
        sftp = ssh.open_sftp()
        
        print("Downloading null_dist.log...")
        sftp.get('proteomics/scratch/null_dist.log', 'scratch/null_dist.log')
        print("Downloading spine_null_distribution.pdf...")
        sftp.get('proteomics/figures/spine_null_distribution.pdf', 'figures/spine_null_distribution.pdf')
        
        sftp.close()
        ssh.close()
        print("Paramiko download complete!")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    fetch_files()
