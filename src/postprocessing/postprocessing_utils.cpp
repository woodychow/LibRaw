/* -*- C++ -*-
 * Copyright 2019-2026 LibRaw LLC (info@libraw.org)
 *
 LibRaw is free software; you can redistribute it and/or modify
 it under the terms of the one of two licenses as you choose:

1. GNU LESSER GENERAL PUBLIC LICENSE version 2.1
   (See file LICENSE.LGPL provided in LibRaw distribution archive for details).

2. COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) Version 1.0
   (See file LICENSE.CDDL provided in LibRaw distribution archive for details).

 */

#include "../../internal/libraw_cxx_defs.h"

#define TBLN 65535

void LibRaw::exp_bef(float shift, float smooth)
{
  // params limits
  if (shift > 8)
    shift = 8;
  if (shift < 0.25)
    shift = 0.25;
  if (smooth < 0.0)
    smooth = 0.0;
  if (smooth > 1.0)
    smooth = 1.0;

  unsigned short *lut = (ushort *)malloc((TBLN + 1) * sizeof(unsigned short));

  if (shift <= 1.0)
  {
    for (int i = 0; i <= TBLN; i++)
      lut[i] = (unsigned short)((float)i * shift);
  }
  else
  {
    float x1, x2, y1, y2;

    float cstops = log(shift) / log(2.0f);
    float room = cstops * 2;
    float roomlin = powf(2.0f, room);
    x2 = (float)TBLN;
    x1 = (x2 + 1) / roomlin - 1;
    y1 = x1 * shift;
    y2 = x2 * (1 + (1 - smooth) * (shift - 1));
    float sq3x = powf(x1 * x1 * x2, 1.0f / 3.0f);
    float B = (y2 - y1 + shift * (3 * x1 - 3.0f * sq3x)) /
              (x2 + 2.0f * x1 - 3.0f * sq3x);
    float A = (shift - B) * 3.0f * powf(x1 * x1, 1.0f / 3.0f);
    float CC = y2 - A * powf(x2, 1.0f / 3.0f) - B * x2;
    for (int i = 0; i <= TBLN; i++)
    {
      float X = (float)i;
      float Y = A * powf(X, 1.0f / 3.0f) + B * X + CC;
      if (i < x1)
        lut[i] = (unsigned short)((float)i * shift);
      else
        lut[i] = Y < 0 ? 0 : (Y > TBLN ? TBLN : (unsigned short)(Y));
    }
  }
  for (int i = 0; i < S.height * S.width; i++)
  {
    imgdata.image[i][0] = lut[imgdata.image[i][0]];
    imgdata.image[i][1] = lut[imgdata.image[i][1]];
    imgdata.image[i][2] = lut[imgdata.image[i][2]];
    imgdata.image[i][3] = lut[imgdata.image[i][3]];
  }

  if (C.data_maximum <= TBLN)
    C.data_maximum = lut[C.data_maximum];
  if (C.maximum <= TBLN)
    C.maximum = lut[C.maximum];
  free(lut);
}

void LibRaw::convert_to_rgb_loop(float out_cam[3][4])
{
  int row, col, c;
  float out[3];
  ushort *img;
  memset(libraw_internal_data.output_data.histogram, 0,
         sizeof(int) * LIBRAW_HISTOGRAM_SIZE * 4);
  if (libraw_internal_data.internal_output_params.raw_color)
  {
#if defined(LIBRAW_USE_OPENMP)
    /* Each thread counts its own rows, then the counts are added: integer sums, so the
       histogram is the same as the serial loop's. */
    const int ncolors = imgdata.idata.colors, nrows = S.height, ncols = S.width;
    int(*hist)[LIBRAW_HISTOGRAM_SIZE] = libraw_internal_data.output_data.histogram;
    ushort(*pix)[4] = imgdata.image;
#pragma omp parallel default(none) shared(hist, pix) firstprivate(ncolors, nrows, ncols)
    {
      int(*local)[LIBRAW_HISTOGRAM_SIZE] = (int(*)[LIBRAW_HISTOGRAM_SIZE])::calloc(4 * LIBRAW_HISTOGRAM_SIZE, sizeof(int));
      if (local)
      {
#pragma omp for schedule(static)
        for (int r = 0; r < nrows; r++)
        {
          ushort *p = pix[(size_t)r * ncols];
          for (int k = 0; k < ncols; k++, p += 4)
            for (int ch = 0; ch < ncolors; ch++)
              local[ch][p[ch] >> 3]++;
        }
#pragma omp critical(libraw_histogram)
        for (int ch = 0; ch < 4; ch++)
          for (int v = 0; v < LIBRAW_HISTOGRAM_SIZE; v++)
            hist[ch][v] += local[ch][v];
        ::free(local);
      }
    }
    /* A thread that could not allocate its counts skipped its rows; count them all again serially. */
    {
      long long counted = 0;
      for (int v = 0; v < LIBRAW_HISTOGRAM_SIZE; v++)
        counted += hist[0][v];
      if (counted != (long long)nrows * ncols)
      {
        memset(hist, 0, sizeof(int) * LIBRAW_HISTOGRAM_SIZE * 4);
        for (img = imgdata.image[0], row = 0; row < S.height; row++)
          for (col = 0; col < S.width; col++, img += 4)
            for (c = 0; c < imgdata.idata.colors; c++)
              hist[c][img[c] >> 3]++;
      }
    }
#else
    for (img = imgdata.image[0], row = 0; row < S.height; row++)
    {
      for (col = 0; col < S.width; col++, img += 4)
      {
        for (c = 0; c < imgdata.idata.colors; c++)
        {
          libraw_internal_data.output_data.histogram[c][img[c] >> 3]++;
        }
      }
    }
#endif
  }
  else if (imgdata.idata.colors == 3)
  {
    for (img = imgdata.image[0], row = 0; row < S.height; row++)
    {
      for (col = 0; col < S.width; col++, img += 4)
      {
        out[0] = out_cam[0][0] * img[0] + out_cam[0][1] * img[1] +
                 out_cam[0][2] * img[2];
        out[1] = out_cam[1][0] * img[0] + out_cam[1][1] * img[1] +
                 out_cam[1][2] * img[2];
        out[2] = out_cam[2][0] * img[0] + out_cam[2][1] * img[1] +
                 out_cam[2][2] * img[2];
        img[0] = CLIP((int)out[0]);
        img[1] = CLIP((int)out[1]);
        img[2] = CLIP((int)out[2]);
        libraw_internal_data.output_data.histogram[0][img[0] >> 3]++;
        libraw_internal_data.output_data.histogram[1][img[1] >> 3]++;
        libraw_internal_data.output_data.histogram[2][img[2] >> 3]++;
      }
    }
  }
  else if (imgdata.idata.colors == 4)
  {
    for (img = imgdata.image[0], row = 0; row < S.height; row++)
    {
      for (col = 0; col < S.width; col++, img += 4)
      {
        out[0] = out_cam[0][0] * img[0] + out_cam[0][1] * img[1] +
                 out_cam[0][2] * img[2] + out_cam[0][3] * img[3];
        out[1] = out_cam[1][0] * img[0] + out_cam[1][1] * img[1] +
                 out_cam[1][2] * img[2] + out_cam[1][3] * img[3];
        out[2] = out_cam[2][0] * img[0] + out_cam[2][1] * img[1] +
                 out_cam[2][2] * img[2] + out_cam[2][3] * img[3];
        img[0] = CLIP((int)out[0]);
        img[1] = CLIP((int)out[1]);
        img[2] = CLIP((int)out[2]);
        libraw_internal_data.output_data.histogram[0][img[0] >> 3]++;
        libraw_internal_data.output_data.histogram[1][img[1] >> 3]++;
        libraw_internal_data.output_data.histogram[2][img[2] >> 3]++;
        libraw_internal_data.output_data.histogram[3][img[3] >> 3]++;
      }
    }
  }
}

void LibRaw::scale_colors_loop(float scale_mul[4])
{
  /* Each pixel is scaled on its own, so the rows can run in parallel. */
  const unsigned size = S.iheight * S.iwidth;
  ushort(*pix)[4] = imgdata.image;
  const unsigned ncols = S.iwidth;
  const unsigned *cbl = C.cblack;
  const float sm[4] = {scale_mul[0], scale_mul[1], scale_mul[2], scale_mul[3]};

  if (C.cblack[4] && C.cblack[5])
  {
#if defined(LIBRAW_USE_OPENMP)
#pragma omp parallel for schedule(static) default(none) shared(pix, cbl) firstprivate(size, ncols, sm)
#endif
    for (int ii = 0; ii < (int)size; ii++)
    {
      const unsigned i = (unsigned)ii;
      for (unsigned c = 0; c < 4; c++)
      {
        int val;
        if (!(val = pix[i][c])) continue;
        val -= cbl[6 + i / ncols % cbl[4] * cbl[5] + i % ncols % cbl[5]];
        val -= cbl[c];
        val = int(val * sm[c]);
        pix[i][c] = CLIP(val);
      }
    }
  }
  else if (C.cblack[0] || C.cblack[1] || C.cblack[2] || C.cblack[3])
  {
#if defined(LIBRAW_USE_OPENMP)
#pragma omp parallel for schedule(static) default(none) shared(pix, cbl) firstprivate(size, sm)
#endif
    for (int ii = 0; ii < (int)size; ii++)
    {
      const unsigned i = (unsigned)ii;
      for (unsigned c = 0; c < 4; c++)
      {
        int val = pix[i][c];
        if (!val) continue;
        val -= cbl[c];
        val = int(val * sm[c]);
        pix[i][c] = CLIP(val);
      }
    }
  }
  else // BL is zero
  {
#if defined(LIBRAW_USE_OPENMP)
#pragma omp parallel for schedule(static) default(none) shared(pix) firstprivate(size, sm)
#endif
    for (int ii = 0; ii < (int)size; ii++)
    {
      const unsigned i = (unsigned)ii;
      for (unsigned c = 0; c < 4; c++)
      {
        int val = pix[i][c];
        val = int(val * sm[c]);
        pix[i][c] = CLIP(val);
      }
    }
  }
}
