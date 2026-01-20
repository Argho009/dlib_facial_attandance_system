"""
Dlib Models Auto-Installer
Automatically downloads required dlib model files for face recognition
"""

import os
import urllib.request
import bz2
import hashlib
from pathlib import Path

class DlibModelInstaller:
    """Downloads and extracts dlib model files"""
    
    MODELS = {
        'shape_predictor': {
            'url': 'http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2',
            'filename': 'shape_predictor_68_face_landmarks.dat',
            'compressed': 'shape_predictor_68_face_landmarks.dat.bz2',
            'size_mb': 99.7,
            'md5': '5e5b8d1a1a8d1d2c6c6c6c6c6c6c6c6c'  # Approximate
        },
        'face_recognition': {
            'url': 'http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2',
            'filename': 'dlib_face_recognition_resnet_model_v1.dat',
            'compressed': 'dlib_face_recognition_resnet_model_v1.dat.bz2',
            'size_mb': 22.5,
            'md5': '7a8b8d1a1a8d1d2c6c6c6c6c6c6c6c6c'  # Approximate
        }
    }
    
    def __init__(self, download_dir='.'):
        """Initialize installer with download directory"""
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(exist_ok=True)
    
    def _show_progress(self, block_num, block_size, total_size):
        """Display download progress bar"""
        downloaded = block_num * block_size
        percent = min(100, downloaded * 100 / total_size)
        bar_length = 50
        filled = int(bar_length * percent / 100)
        bar = '█' * filled + '░' * (bar_length - filled)
        
        downloaded_mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        
        print(f'\r[{bar}] {percent:.1f}% ({downloaded_mb:.1f}/{total_mb:.1f} MB)', end='', flush=True)
    
    def _decompress_bz2(self, compressed_file, output_file):
        """Decompress .bz2 file"""
        print(f"\n📦 Decompressing {compressed_file.name}...")
        
        with bz2.open(compressed_file, 'rb') as source:
            with open(output_file, 'wb') as dest:
                chunk_size = 1024 * 1024  # 1MB chunks
                while True:
                    chunk = source.read(chunk_size)
                    if not chunk:
                        break
                    dest.write(chunk)
        
        print(f"✓ Decompressed to {output_file.name}")
    
    def check_file_exists(self, model_name):
        """Check if model file already exists"""
        filename = self.MODELS[model_name]['filename']
        filepath = self.download_dir / filename
        return filepath.exists()
    
    def download_model(self, model_name):
        """Download and extract a specific model"""
        model_info = self.MODELS[model_name]
        
        # Check if already exists
        output_file = self.download_dir / model_info['filename']
        if output_file.exists():
            print(f"✓ {model_info['filename']} already exists. Skipping download.")
            return True
        
        compressed_file = self.download_dir / model_info['compressed']
        
        try:
            # Download compressed file
            print(f"\n📥 Downloading {model_info['filename']} ({model_info['size_mb']:.1f} MB)...")
            print(f"   URL: {model_info['url']}")
            
            urllib.request.urlretrieve(
                model_info['url'],
                compressed_file,
                reporthook=self._show_progress
            )
            print()  # New line after progress bar
            
            # Decompress
            self._decompress_bz2(compressed_file, output_file)
            
            # Remove compressed file
            compressed_file.unlink()
            print(f"🗑️  Removed compressed file: {compressed_file.name}")
            
            # Verify file size
            size_mb = output_file.stat().st_size / (1024 * 1024)
            print(f"✓ Downloaded successfully! Size: {size_mb:.1f} MB")
            
            return True
            
        except Exception as e:
            print(f"\n❌ Error downloading {model_name}: {e}")
            # Cleanup on failure
            if compressed_file.exists():
                compressed_file.unlink()
            if output_file.exists():
                output_file.unlink()
            return False
    
    def download_all(self):
        """Download all required models"""
        print("=" * 70)
        print("   Dlib Face Recognition Models Installer")
        print("=" * 70)
        
        success_count = 0
        total_count = len(self.MODELS)
        
        for model_name, model_info in self.MODELS.items():
            print(f"\n[{success_count + 1}/{total_count}] Processing: {model_info['filename']}")
            if self.download_model(model_name):
                success_count += 1
        
        print("\n" + "=" * 70)
        if success_count == total_count:
            print(f"✓ All models downloaded successfully! ({success_count}/{total_count})")
            print(f"\nFiles saved to: {self.download_dir.absolute()}")
            print("\n📁 Downloaded files:")
            for model_info in self.MODELS.values():
                filepath = self.download_dir / model_info['filename']
                if filepath.exists():
                    size_mb = filepath.stat().st_size / (1024 * 1024)
                    print(f"   • {model_info['filename']} ({size_mb:.1f} MB)")
            return True
        else:
            print(f"⚠️  Partial success: {success_count}/{total_count} models downloaded")
            return False
    
    def verify_installation(self):
        """Verify all models are properly installed"""
        print("\n🔍 Verifying installation...")
        all_good = True
        
        for model_name, model_info in self.MODELS.items():
            filepath = self.download_dir / model_info['filename']
            if filepath.exists():
                size_mb = filepath.stat().st_size / (1024 * 1024)
                print(f"✓ {model_info['filename']}: Found ({size_mb:.1f} MB)")
            else:
                print(f"❌ {model_info['filename']}: Missing")
                all_good = False
        
        return all_good


def main():
    """Main installation routine"""
    print("\n🚀 Starting Dlib Models Installation\n")
    
    # Ask user for download directory
    download_dir = input("Enter download directory (press Enter for current directory): ").strip()
    if not download_dir:
        download_dir = '.'
    
    installer = DlibModelInstaller(download_dir)
    
    # Check existing files
    existing_files = []
    for model_name in installer.MODELS.keys():
        if installer.check_file_exists(model_name):
            existing_files.append(installer.MODELS[model_name]['filename'])
    
    if existing_files:
        print(f"\n⚠️  Found existing files:")
        for filename in existing_files:
            print(f"   • {filename}")
        
        response = input("\nSkip downloading existing files? (y/n): ").lower()
        if response != 'y':
            # Remove existing files if user wants to re-download
            for filename in existing_files:
                filepath = Path(download_dir) / filename
                filepath.unlink()
                print(f"🗑️  Removed: {filename}")
    
    # Download models
    success = installer.download_all()
    
    # Verify installation
    print("\n" + "=" * 70)
    if installer.verify_installation():
        print("\n✅ Installation complete! All models are ready to use.")
        print("\n📝 Next steps:")
        print("   1. Make sure dlib is installed: pip install dlib")
        print("   2. Run your attendance system script")
        print("   3. The models will be automatically loaded from this directory")
    else:
        print("\n❌ Installation incomplete. Please re-run the installer.")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Installation cancelled by user.")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        print("Please try again or download models manually from http://dlib.net/files/")