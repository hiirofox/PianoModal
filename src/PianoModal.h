#pragma once

#include <vector>
#include <cmath>
#include "utils.h"

namespace PianoModal
{
	constexpr static double M_PI = 3.1415926535897932384626433;
	template <typename Sample, int NumLayers>
	class LatticeIIR
	{
	private:
		Sample z[NumLayers];
		Sample k[NumLayers], g[NumLayers + 1];

		template<int layer>
		inline std::tuple<Sample, Sample> ProcessLattice(Sample x)
		{
			if constexpr (layer >= NumLayers) return { x,x * g[layer] };
			else
			{
				Sample z1 = z[layer];
				Sample a = x - z1 * k[layer];
				auto [next, sum] = ProcessLattice<layer + 1>(a);
				z[layer] = next;
				Sample y = z1 + a * k[layer];
				return { y ,sum + g[layer] * y };
			}
		}
	public:
		constexpr static int NumParams = NumLayers * 2 + 1;
		void InitParams(Sample* out) //直通
		{
			for (int i = 0; i < NumLayers; ++i)k[i] = 0.;
			for (int i = 0; i < NumLayers + 1; ++i)g[i] = 0.;
			g[NumLayers] = 1.;
			if (out) ParamsToVec(out);
		}
		void VecToParams(Sample* in)
		{
			int pos = 0;
			for (int i = 0; i < NumLayers; ++i)
				k[i] = tanh(in[pos++]);
			for (int i = 0; i < NumLayers + 1; ++i)
				g[i] = in[pos++];
		}
		void ParamsToVec(Sample* out)
		{
			int pos = 0;
			for (int i = 0; i < NumLayers; ++i)
				out[pos++] = atanh(k[i]);
			for (int i = 0; i < NumLayers + 1; ++i)
				out[pos++] = g[i];
		}
		void Reset()
		{
			for (int i = 0; i < NumLayers; ++i)z[i] = 0.;
		}
		inline Sample ProcessSample(Sample x)
		{
			auto [next, sum] = ProcessLattice<0>(x);
			return sum;
		}
	};
	class ModalData
	{
	public:
		constexpr static int WindowSize = 65536;
		constexpr static int HopSize = 512;
	private:
		std::vector<float> lastphi;
		std::vector<float> tmpre;
		std::vector<float> tmpim;
		std::vector<std::vector<float>> freqs;
		std::vector<std::vector<float>> mags;

		std::vector<float> bucketMag;
		std::vector<float> bucketEnergy;
		std::vector<float> bucketFreq;

		std::vector<int> modalIndexs;//存第几泛音
		std::vector<int> modalBins;//存这个泛音在mags里的bin

		int numWindows = 0;

		inline float princarg(float x) { return std::fmodf(x + M_PI, 2. * M_PI) - M_PI; }
	public:
		void Analyze(float* target, int numSamples, int note, float sampleRate)
		{
			numWindows = (numSamples - WindowSize) / HopSize;
			lastphi.resize(WindowSize);
			tmpre.resize(WindowSize);
			tmpim.resize(WindowSize);
			freqs.resize(numWindows);
			mags.resize(numWindows);
			bucketMag.resize(WindowSize / 2);
			bucketEnergy.resize(WindowSize / 2);
			bucketFreq.resize(WindowSize / 2);
			for (auto& v : bucketMag)v = 0.;
			for (auto& v : bucketEnergy)v = 0.;
			for (auto& v : bucketFreq)v = 0.;
			for (int n = 0; n < numWindows; ++n)
			{
				freqs[n].resize(WindowSize / 2);
				mags[n].resize(WindowSize / 2);
				int start = n * HopSize;
				for (int i = 0; i < WindowSize; ++i)
				{
					float window = 0.5 - 0.5 * std::cos((float)i / WindowSize * 2. * M_PI);
					tmpre[i] = target[i + start] * window;
					tmpim[i] = 0.;
				}
				FFT<float>(tmpre.data(), tmpim.data(), WindowSize, false);
				for (int i = 1; i < WindowSize / 2; ++i)
				{
					float wk = M_PI / (WindowSize / 2.) * i;
					float phi = std::atan2(tmpim[i], tmpre[i]);
					float dphi = princarg(phi - lastphi[i] - wk * HopSize);
					lastphi[i] = phi;
					float freq = wk + dphi / HopSize;//WindowSize/2 -> nyquist freq -> pi
					freqs[n][i] = freq;
					float mag = std::sqrt(tmpre[i] * tmpre[i] + tmpim[i] * tmpim[i]);
					mags[n][i] = mag;

					bucketMag[i] += mag;
					float energy = mag;
					bucketEnergy[i] += energy;
					bucketFreq[i] += energy * freq;
				}
			}
			//WindowSize / 2下每bin最大期望频率
			for (int i = 1; i < WindowSize / 2; ++i)
				bucketFreq[i] /= bucketEnergy[i];

			double magavg = 0.;
			for (int i = 1; i < WindowSize / 2; ++i)
				magavg += bucketMag[i];
			magavg /= WindowSize / 2;
			float threshold = magavg * 0.25;

			float f0 = 440.f * std::pow(2.f, (float)(note - 69) / 12.f);
			float searchWidth = f0 * WindowSize / sampleRate;
			printf("search width:%.5f\n", searchWidth);
			float start = 0;
			float lastfreq = 0;
			modalIndexs.clear();
			for (int n = 0;; ++n)
			{
				if (start >= WindowSize * 2 / 3 / 2)break;
				int maxidx = 0;
				float maxv = -999999999;
				for (int i = start + searchWidth / 2; i < start + 2. * searchWidth - searchWidth / 2 && i < WindowSize / 2; ++i)
				{
					if (bucketMag[i] > maxv)
					{
						maxv = bucketMag[i];
						maxidx = i;
					}
				}
				if (bucketMag[maxidx] > threshold)
				{
					printf("idx=%d freq=%.5f mag=%.5f dfreq:%.5f\n", maxidx, bucketFreq[maxidx], bucketMag[maxidx], bucketFreq[maxidx] - lastfreq);
					modalIndexs.push_back(n);
					modalBins.push_back(maxidx);
				}
				else
				{
					printf("x\n");
				}
				lastfreq = bucketFreq[maxidx];
				start = maxidx;
			}
		}
		void Train()
		{
			for (int i = 0; i < modalIndexs.size(); ++i)
			{
				std::vector<float> magwave;
				magwave.clear();
				int modalbin = modalBins[i];
				for (int j = 0; j < numWindows; ++j)
					magwave.push_back(mags[j][modalbin]);
			}
		}
	};
}