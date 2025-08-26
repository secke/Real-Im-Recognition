import os
import shutil

# Define input and output directories
input_directory = "../Photos_Talents"  
output_directory = "Students_Images" 

# Create the output directory if it doesn't exist
os.makedirs(output_directory, exist_ok=True)

# Iterate over all files in the input directory
for filename in os.listdir(input_directory):
    file_path = os.path.join(input_directory, filename)

    # Check if it's a file (skip subdirectories)
    if os.path.isfile(file_path):
        # Extract student name (filename without extension)
        student_name = os.path.splitext(filename)[0]

        # Create a subdirectory for the student
        student_dir = os.path.join(output_directory, student_name)
        os.makedirs(student_dir, exist_ok=True)

        # Move the student's image to the new subdirectory
        shutil.copy(file_path, os.path.join(student_dir, filename))

print("Student images have been organized successfully.")

