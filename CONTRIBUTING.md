# Contributing to CNN Image Classification

Thanks for taking a look! Feedback, reproducible bug reports and thoughtful improvement proposals are welcome.

## Start here

- Improve documentation for acquiring licensed training images.
- Suggest an independent unseen test-set evaluation checklist.
- Report a reproducible preprocessing or prediction issue using the synthetic smoke examples.

## Run and check the project

Use Python 3.12 and a virtual environment. Follow the repository [README](README.md) for the complete setup.

```bash
python -m pip install -r requirements.txt
python main.py --smoke
python -m unittest discover -s tests
```

## Report a problem or propose an improvement

1. Search the [existing issues](https://github.com/Vipin-07/CNN-Image-Classification/issues) to avoid duplicates.
2. Open a focused issue that describes what you tried, the expected result, what occurred, and the relevant operating system/browser or environment. Include a minimal example if possible.
3. Discuss the proposal with the maintainer before preparing a code change. Keep any agreed change focused, update the relevant documentation, and run the checks above before submitting it for review.

## Privacy and permissions

Use licensed images or the generated shape examples. Smoke metrics are not real cat/dog accuracy; never upload private datasets or unlicensed image collections. The original source code is available under the [MIT License](LICENSE), within its defined code-only scope. Project names, branding, screenshots, datasets, model weights, media and other excluded content are not covered. Third-party materials retain their own permissions; contribute only work you have the right to share. No credentials, private records or API keys should be included in any issue or pull request.
