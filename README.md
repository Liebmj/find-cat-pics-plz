# Photo finder

Finds the original of a picture on a big, disorganized drive when all you have is a poor copy of
it, such as a phone photo of a computer screen. It searches the drive and shows you at most 11
pictures to check by eye.

Your pictures never leave your PC, and the drive you search is only read, never changed.

## What you need

- Windows 10 or 11 (64-bit) and an internet connection for the first run
- About 10 GB free for the program, plus about 13 GB for every 100,000 pictures on the drive
- An NVIDIA graphics card makes it faster, but it works without one

You don't need to install Python or anything else yourself.

## 1. Get it

Open PowerShell and run these, using this page's address from the green **Code** button:

    git clone <address of this repository> photofinder
    cd photofinder

No git? Choose **Code > Download ZIP**, extract it, and `cd` into the extracted folder.

Put it on a drive with plenty of space, and not on the drive you are going to search.

## 2. Prepare the photo you have

Open it in the Windows Photos app and **crop it to just the picture you are looking for**. Leave
out the monitor and the room. This makes the biggest difference to the result. If you can retake
it, hold the camera straight on, fill the frame, and make sure it is sharp.

## 3. Search

    .\photofinder.cmd

It asks for your photo (drag the file into the window) and for the drive to search, such as `E:\`.
You can also give both at once:

    .\photofinder.cmd "C:\Users\you\Pictures\cat.jpg" E:\

The first run downloads about 3 GB. Then it reads the whole drive, which takes several hours for
1 TB, so overnight is a good time. It keeps the PC awake; on a laptop, plug it in and leave the lid
open. You can press Ctrl+C at any time and run the same command later to carry on.

## 4. Check the results

A page opens in your browser with your photo at the top and the closest pictures below. Click a
file name to open it, or copy its location into File Explorer.

- **Strong match** means the details line up, so it is very likely the same picture.
- The others are the most similar-looking pictures. Yours may still be among them.
- Copies of one picture are listed together, largest first. The largest is usually the original.

**Not there?** Crop more tightly, or try a sharper photo, and run it again. It remembers the drive,
so the next search is much quicker. If a picture from the same day shows up, look in its folder.

It does not look inside zip files, phone backups or videos, and it cannot see deleted files. If the
picture may have been deleted, stop saving things to that drive: it might still be recoverable.

## If something goes wrong

| Problem | What to do |
|---|---|
| Setup stops partway | Check the internet connection and run it again |
| "Windows protected your PC" | Choose **More info > Run anyway** |
| "using the processor" although you have an NVIDIA card | Update the NVIDIA driver; it still works meanwhile |
| "could not read" messages | Normal for a few damaged files; it carries on |
| "database or disk is full" | Free up space on the drive this folder is on, then run it again |

## Removing it

Delete this folder. Everything it installed or saved is inside, including `index.sqlite` (file
names and image data from the drive) and `results.html` (small copies of pictures). Don't share
those two files.

## How it works

Every file is identified by content, not by name. Pictures are compared in two ways: matching
small details under a single perspective tilt (SIFT), and overall similarity from a vision model
that runs on your PC (DINOv2). It reads JPEG, PNG, HEIC, TIFF, WebP, GIF, PSD and most camera RAW
files. To run the tests: `.venv\Scripts\python -m unittest`
