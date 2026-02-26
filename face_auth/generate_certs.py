import os
from OpenSSL import SSL, crypto

CERT_FILE = 'cert.pem'
KEY_FILE = 'key.pem'

def generate_self_signed_cert_if_needed():
    """Checks for certificate files and generates them if they don't exist."""
    if os.path.exists(CERT_FILE) and os.path.exists(KEY_FILE):
        print(f"SSL certificates '{CERT_FILE}' and '{KEY_FILE}' already exist. Skipping generation.")
        return

    print("Generating a new self-signed SSL certificate for HTTPS...")

    # Key generation
    k = crypto.PKey()
    k.generate_key(crypto.TYPE_RSA, 2048)
    
    # Certificate generation
    cert = crypto.X509()
    cert.get_subject().CN = "localhost"  # Subject Common Name
    cert.set_serial_number(1000)
    cert.gmtime_adj_notBefore(0)
    cert.gmtime_adj_notAfter(10 * 365 * 24 * 60 * 60) # Valid for 10 years
    cert.set_issuer(cert.get_subject())
    cert.set_pubkey(k)
    cert.sign(k, 'sha256')
    
    # Save the files
    with open(CERT_FILE, "wb") as f:
        f.write(crypto.dump_certificate(crypto.FILETYPE_PEM, cert))
    with open(KEY_FILE, "wb") as f:
        f.write(crypto.dump_privatekey(crypto.FILETYPE_PEM, k))
        
    print(f"✅ SUCCESS: '{CERT_FILE}' and '{KEY_FILE}' have been created in the current directory.")

if __name__ == '__main__':
    try:
        generate_self_signed_cert_if_needed()
    except ImportError:
        print("="*60)
        print("ERROR: pyOpenSSL is not installed.")
        print("Please run this command: pip install pyopenssl")
        print("="*60)
    except Exception as e:
        print(f"An unexpected error occurred during certificate generation: {e}")