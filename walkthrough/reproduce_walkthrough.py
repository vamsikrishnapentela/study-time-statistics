"""Reproducible walkthrough using the eight paired values stated in the assignment prompt.

The original Sheet 3 file was not attached to this conversation. If its code uses
additional/different inputs, replace the arrays below with the exact Sheet 3 inputs.
"""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("SHEET 3 WALKTHROUGH REPRODUCTION — PROMPT SAMPLE")
print("study_hours =", study_hours.tolist())
print("quiz_marks  =", quiz_marks.tolist())
print("mean(hours) =", round(float(np.mean(study_hours)), 4))
print("median(hours) =", round(float(np.median(study_hours)), 4))
print("population variance(hours) =", round(float(np.var(study_hours, ddof=0)), 4))
print("sample variance(hours) =", round(float(np.var(study_hours, ddof=1)), 4))
print("dot([1, 2, 3], [4, 5, 6]) =", int(np.dot([1, 2, 3], [4, 5, 6])))
print("sample covariance(hours, marks) =", round(float(np.cov(study_hours, quiz_marks, ddof=1)[0, 1]), 4))
print("correlation(hours, marks) =", round(float(np.corrcoef(study_hours, quiz_marks)[0, 1]), 4))
