#pragma once

#include <algorithm>
#include <cmath>

template <typename Sample>
inline void FFT(Sample* re, Sample* im, int n, int inverse) {
	for (int i = 1, j = 0; i < n; i++) {
		int bit = n >> 1;
		for (; j & bit; bit >>= 1) j ^= bit;
		j ^= bit;
		if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
	}
	for (int len = 2; len <= n; len <<= 1) {
		Sample ang = 2.0 * std::acos(-1.0) / len * (inverse ? 1 : -1);
		Sample wlen_r = std::cos(ang), wlen_i = std::sin(ang);
		for (int i = 0; i < n; i += len) {
			Sample wr = 1, wi = 0;
			for (int j = 0; j < len / 2; j++) {
				int u = i + j, v = i + j + len / 2;
				Sample vr = re[v] * wr - im[v] * wi, vi = re[v] * wi + im[v] * wr;
				re[v] = re[u] - vr; im[v] = im[u] - vi;
				re[u] += vr; im[u] += vi;
				Sample t = wr * wlen_r - wi * wlen_i;
				wi = wr * wlen_i + wi * wlen_r; wr = t;
			}
		}
	}
	if (inverse) for (int i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}