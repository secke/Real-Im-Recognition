# Real-Im-Recognition

A PyTorch-based real-time face recognition application designed for student identification using deep learning models.

## Features

- **Real-time Face Detection**: Uses MTCNN (Multi-task CNN) for accurate face detection
- **Face Recognition**: Leverages InceptionResnetV1 pre-trained on VGGFace2 for face recognition
- **Web Interface**: Built with Streamlit for easy interaction
- **GPU Support**: Automatically utilizes CUDA if available
- **Student Database**: Organized student image directory structure

## Requirements

```bash
pip install torch torchvision
pip install facenet-pytorch
pip install streamlit
pip install opencv-python
pip install pillow
pip install numpy
```

## Installation

1. Clone the repository
2. Install the required dependencies (see Requirements section)
3. Organize student images using the provided script

## Usage

### Setting up Student Images

1. Place student photos in a directory named `Photos_Talents` (parent directory)
2. Run the organization script:
```bash
python generate_students_dir.py
```
This will create a `Students_Images` directory with organized subdirectories for each student.

### Running the Application

```bash
streamlit run torch_students.py
```

The application will:
- Load all student images from the `Students_Images` directory
- Create face embeddings for known students
- Start a webcam interface for real-time recognition
- Display recognized student names with bounding boxes

## Project Structure

```
├── Students_Images/           # Organized student photos (auto-generated)
│   ├── 1- student1/
│   │   └── 1- student1.jpg
│   ├── 2-student2/
│   │   └── 2-student2.jpg
│   └── ...
├── torch_students.py          # Main face recognition application
├── generate_students_dir.py   # Student image organization script
└── README.md
```

## How It Works

1. **Face Detection**: MTCNN detects faces in images/video frames
2. **Feature Extraction**: InceptionResnetV1 extracts 512-dimensional embeddings
3. **Face Matching**: Cosine distance comparison against known student embeddings
4. **Recognition**: Displays student name if similarity exceeds threshold

## Technical Details

- **Model**: InceptionResnetV1 pre-trained on VGGFace2 dataset
- **Face Detection**: MTCNN with configurable thresholds
- **Distance Metric**: Cosine distance for face comparison
- **Recognition Threshold**: Default 1.0 (adjustable)
- **Image Formats**: Supports PNG, JPG, JPEG

## Configuration

- Modify `threshold` parameter in `find_best_match()` to adjust recognition sensitivity
- Adjust MTCNN parameters in `__init__()` for different face detection requirements
- Change `KNOWN_FACES_DIR` in `main()` to use a different student image directory

## Notes

This system is designed for educational purposes and student identification in controlled environments. Ensure proper consent and privacy considerations when using face recognition technology.
