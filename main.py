"""Run Four Frames Studio: python main.py [scan.jpg | 4 frame files | project.ffproj]"""
import sys

from fourframes.app import main

if __name__ == "__main__":
    sys.exit(main())
