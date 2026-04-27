#pragma once
#include <math.h>

struct complex
{
	double a = 0.0;
	double b = 0.0;

	constexpr complex() = default;
	constexpr complex(double _a) :a{ _a } {}
	constexpr complex(double _a, double _b) : a{ _a }, b{ _b } {}

	friend constexpr complex operator*(const complex& r, const complex& s)
	{
		return complex{ r.a * s.a - r.b * s.b, r.a * s.b + r.b * s.a };
	}

	friend constexpr complex operator+(const complex& r, const complex& s)
	{
		return complex{ r.a + s.a, r.b + s.b };
	}

	friend constexpr complex operator-(const complex& r, const complex& s)
	{
		return complex{ r.a - s.a, r.b - s.b };
	}

	friend constexpr complex operator+(const complex& z, double s)
	{
		return complex{ z.a + s, z.b };
	}

	friend constexpr complex operator+(double s, const complex& z)
	{
		return complex{ s + z.a, z.b };
	}

	friend constexpr complex operator*(const complex& z, double s)
	{
		return complex{ z.a * s, z.b * s };
	}

	friend constexpr complex operator*(double s, const complex& z)
	{
		return complex{ s * z.a, s * z.b };
	}

	friend constexpr complex operator/(const complex& z, double d)
	{
		return complex{ z.a / d, z.b / d };
	}

	constexpr complex operator-() const
	{
		return complex{ -a, -b };
	}

	constexpr complex& operator*=(const complex& other) { return *this = *this * other; }
	constexpr complex& operator+=(const complex& other) { return *this = *this + other; }

	inline double abs() const
	{
		return sqrt(a * a + b * b);
	}

	inline double angle() const
	{
		return atan2(b, a);
	}

	constexpr complex conj() const
	{
		return { a, -b };
	}

	constexpr complex times_i() const
	{
		return { -b, a };
	}

	inline complex self_exp() const
	{
		double pw = a ? exp(a) : 1.0;
		return { pw * cos(b), pw * sin(b) };
	}
};