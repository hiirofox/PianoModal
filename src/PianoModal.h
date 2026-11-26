#pragma once

#include <vector>
#include <cmath>
#include "utils.h"
#include "SimdType.h"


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

	template <typename Sample, int NumLatticeLayers>
	class NLCells2
	{
	public:
		constexpr static int NumCells = 2;
		constexpr static int NumParams = NumCells * (LatticeIIR<Sample, NumLatticeLayers>::NumParams + 8);
	private:
		LatticeIIR<Sample, NumLatticeLayers> iirs[NumCells];
		Sample gnlout[NumCells], gdry[NumCells];
		Sample a1[NumCells], a2[NumCells], a3[NumCells];
		Sample b1[NumCells], b2[NumCells], b3[NumCells];
		Sample Nonlinear(Sample x, int i)
		{
			Sample absx = abs(x);
			Sample x2 = absx * absx;
			Sample x3 = x2 * absx;
			Sample num = b1[i] * absx + b2[i] * x2 + b3[i] * x3;
			Sample den = abs(a1[i] * absx + a2[i] * x2 + a3[i] * x3) + 1.;
			return copysign(num / den, x);
		}
	public:
		void InitParams(Sample* out) //直通
		{
			for (int i = 0; i < NumCells; ++i)
			{
				iirs[i].InitParams(out);
				gnlout[i] = 1.;
				gdry[i] = 0.;
				a1[i] = 0.;
				a2[i] = 0.;
				a3[i] = 0.;
				b1[i] = 1.;
				b2[i] = 0.;
				b3[i] = 0.;
			}
			if (out) ParamsToVec(out);
		}
		void VecToParams(Sample* in)
		{
			int pos = 0;
			for (int i = 0; i < NumCells; ++i)
			{
				iirs[i].VecToParams(in + pos);
				pos += LatticeIIR<Sample, NumLatticeLayers>::NumParams;
				gnlout[i] = in[pos++];
				gdry[i] = in[pos++];
				a1[i] = in[pos++];
				a2[i] = in[pos++];
				a3[i] = in[pos++];
				b1[i] = in[pos++];
				b2[i] = in[pos++];
				b3[i] = in[pos++];
			}
		}
		void ParamsToVec(Sample* out)
		{
			int pos = 0;
			for (int i = 0; i < NumCells; ++i)
			{
				iirs[i].ParamsToVec(out + pos);
				pos += LatticeIIR<Sample, NumLatticeLayers>::NumParams;
				out[pos++] = gnlout[i];
				out[pos++] = gdry[i];
				out[pos++] = a1[i];
				out[pos++] = a2[i];
				out[pos++] = a3[i];
				out[pos++] = b1[i];
				out[pos++] = b2[i];
				out[pos++] = b3[i];
			}
		}
		void Reset()
		{
			for (int i = 0; i < NumCells; ++i)
				iirs[i].Reset();
		}
		inline Sample ProcessSample(Sample x)
		{
			for (int i = 0; i < NumCells; ++i)
				x = Nonlinear(iirs[i].ProcessSample(x), i) * gnlout[i] + x * gdry[i];
			return x;
		}
	};

	template<typename Sample>
	class Adam
	{
		std::vector<Sample> m_, v_, bp;
		int steps_ = 0;

		Sample lr_;
		Sample b1_, b2_;
		Sample eps_ = Sample(1e-8);

	public:
		Adam(Sample lr = Sample(.001)) : lr_(lr), b1_(.99), b2_(.9999) {}

		void Reset(int n)
		{
			m_.clear();
			v_.clear();
			bp.clear();
			steps_ = 0;
		}
		float lastloss = 9999999, bestloss = 9999999.;
		int failiter = 0;
		Sample Update(Sample* params, Sample* grads, int numParams, Sample loss)
		{
			if ((int)m_.size() != numParams)
			{
				m_.resize(numParams, 0.);
				v_.resize(numParams, 0.);
				bp.resize(numParams, 0.);
			}
			++steps_;

			if (loss < lastloss)lr_ *= 1.01;
			else lr_ *= 0.9, failiter++;
			lastloss = loss;

			if (loss < bestloss)//最好参数
			{
				bestloss = loss;
				for (int i = 0; i < numParams; ++i)
					bp[i] = params[i];
				failiter = 0;
			}
			if (failiter > 20)//fallback机制，当一直失败20次时进行
			{
				for (int i = 0; i < numParams; ++i)
					params[i] = bp[i];
				lr_ *= 0.1;
			}

			const Sample c1 = Sample(1) - Sample(std::pow(double(b1_), steps_));
			const Sample c2 = Sample(1) - Sample(std::pow(double(b2_), steps_));
			const Sample oneMinusB1 = Sample(1) - b1_;
			const Sample oneMinusB2 = Sample(1) - b2_;
			for (int i = 0; i < numParams; ++i)
			{
				const Sample g = grads[i];
				m_[i] = b1_ * m_[i] + oneMinusB1 * g;
				v_[i] = b2_ * v_[i] + oneMinusB2 * g * g;
				const Sample mhat = m_[i] / c1;
				const Sample vhat = v_[i] / c2;
				params[i] -= lr_ * mhat / (Sample(std::sqrt(double(vhat))) + eps_);
			}


			return loss;
		}
	};
	class TrainResonantor
	{
	private:
		constexpr static int NumLayers = 6;
		constexpr static int NumParams = LatticeIIR<float, NumLayers>::NumParams;
		LatticeIIR<double, NumLayers> tmpreso;
		using BatchSample = SimdHelper::simd_t<double, NumParams + 1>;
		LatticeIIR<BatchSample, NumLayers> reso;
		double params[NumParams];
		double grads[NumParams];
		BatchSample batchParams[NumParams];

	public:
		double randf()
		{
			return ((float)rand() / RAND_MAX) * ((float)rand() / RAND_MAX) * (rand() % 2 ? 1 : -1);
		}
		void Train(std::vector<float>& magwave)
		{
			Adam<double> opt{ .001 };
			tmpreso.InitParams(params);//初始化参数

			const double eps = 1e-8;
			double lossStart, lossEnd;
			for (int iter = 0; iter < 5000; ++iter)
			{
				for (int j = 0; j < NumParams; ++j)
				{
					batchParams[j].dat[NumParams] = params[j];
					for (int k = 0; k < NumParams; ++k)
					{
						if (0) batchParams[j].dat[k] = params[j] + randf() * eps;
						else batchParams[j].dat[k] = params[j] + (k == j ? eps : 0.);
					}
				}
				reso.Reset();
				reso.VecToParams(batchParams);
				BatchSample y = reso.ProcessSample(1.0);//impulse reject
				BatchSample mse = 0.0;
				for (int i = 0; i < magwave.size(); ++i)
				{
					double target = magwave[i];
					mse += (y - target) * (y - target);
					y = reso.ProcessSample(0.0);
				}
				mse /= (double)magwave.size();

				if (0)
				{
					for (int j = 0; j < NumParams; ++j) grads[j] = 0.;
					for (int k = 0; k < NumParams; ++k)
						for (int j = 0; j < NumParams; ++j)
							grads[j] += (mse.dat[k] - mse.dat[NumParams]) * (batchParams[j].dat[k] - params[j]) / (eps * eps);
				}
				else
				{
					for (int j = 0; j < NumParams; ++j)
						grads[j] = (mse.dat[j] - mse.dat[NumParams]) / eps;
				}



				if (iter == 10)
					lossStart = mse.dat[NumParams];
				lossEnd = mse.dat[NumParams];

				opt.Update(params, grads, NumParams, mse.dat[NumParams]);
				//printf("iter:%d loss:%.5f\n", iter, mse.dat[NumParams]);
			}
			printf("loss: %.5f -> %.5f\n", lossStart, lossEnd);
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

		TrainResonantor trainResonantor;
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
			Train();
		}
		void Train()
		{
			for (int i = 0; i < modalIndexs.size(); ++i)
			{
				std::vector<float> magwave;
				magwave.clear();
				int modalbin = modalBins[i];
				for (int j = 0; j < numWindows; ++j)
				{
					float v = mags[j][modalbin - 1] + mags[j][modalbin + 0] + mags[j][modalbin + 1];
					magwave.push_back(v / 3.);
				}
				float minv = 999999999., maxv = -9999999999.;
				float avgv = 0.;
				for (int j = 0; j < numWindows; ++j)
				{
					float v = std::log(magwave[j] + 1e-8);
					magwave[j] = v;
					avgv += v;
					if (v > maxv) maxv = v;
					if (v < minv)minv = v;
				}
				avgv /= numWindows;
				for (int j = 0; j < numWindows; ++j)
				{
					magwave[j] = (magwave[j] - avgv) / (maxv - minv);
				}

				trainResonantor.Train(magwave);
			}
		}
	};
}