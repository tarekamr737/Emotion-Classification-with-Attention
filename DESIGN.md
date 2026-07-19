---
name: Precision Tech
colors:
  surface: '#f8f9ff'
  surface-dim: '#cbdbf5'
  surface-bright: '#f8f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#eff4ff'
  surface-container: '#e5eeff'
  surface-container-high: '#dce9ff'
  surface-container-highest: '#d3e4fe'
  on-surface: '#0b1c30'
  on-surface-variant: '#464555'
  inverse-surface: '#213145'
  inverse-on-surface: '#eaf1ff'
  outline: '#777587'
  outline-variant: '#c7c4d8'
  surface-tint: '#4d44e3'
  primary: '#3525cd'
  on-primary: '#ffffff'
  primary-container: '#4f46e5'
  on-primary-container: '#dad7ff'
  inverse-primary: '#c3c0ff'
  secondary: '#565e74'
  on-secondary: '#ffffff'
  secondary-container: '#dae2fd'
  on-secondary-container: '#5c647a'
  tertiary: '#46494b'
  on-tertiary: '#ffffff'
  tertiary-container: '#5e6163'
  on-tertiary-container: '#dadcde'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#e2dfff'
  primary-fixed-dim: '#c3c0ff'
  on-primary-fixed: '#0f0069'
  on-primary-fixed-variant: '#3323cc'
  secondary-fixed: '#dae2fd'
  secondary-fixed-dim: '#bec6e0'
  on-secondary-fixed: '#131b2e'
  on-secondary-fixed-variant: '#3f465c'
  tertiary-fixed: '#e0e3e5'
  tertiary-fixed-dim: '#c4c7c9'
  on-tertiary-fixed: '#191c1e'
  on-tertiary-fixed-variant: '#444749'
  background: '#f8f9ff'
  on-background: '#0b1c30'
  surface-variant: '#d3e4fe'
typography:
  display:
    fontFamily: Geist
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Geist
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Geist
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Geist
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.01em
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
    letterSpacing: '0'
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
    letterSpacing: '0'
  body-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
    letterSpacing: '0'
  label-md:
    fontFamily: Geist
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
    letterSpacing: 0.02em
  label-sm:
    fontFamily: Geist
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.05em
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  base: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 40px
  2xl: 64px
  gutter: 24px
  margin-mobile: 16px
  margin-desktop: 48px
---

## Brand & Style

This design system is built on the principles of **Modern Minimalism** and **High-Contrast Professionalism**. It is designed for high-growth technology platforms that require a sense of absolute reliability, technical precision, and effortless clarity. 

The aesthetic is characterized by a "Swiss-inspired" digital layout: ample white space, a rigorous adherence to grid systems, and a restricted color palette that allows content to remain the primary focus. While the foundation is stark and clean, the interaction model uses subtle elevation and crisp borders to provide tactile feedback and maintain a structured information hierarchy. The emotional goal is to evoke confidence, intelligence, and speed.

## Colors

The color strategy utilizes a high-contrast foundation to ensure maximum readability and a professional "SaaS" feel.

- **Primary (Indigo):** Used for primary actions, active states, and brand highlights. It provides a vibrant focal point against the neutral backdrop.
- **Secondary (Slate Dark):** Used for headings and high-emphasis text to provide a grounded, authoritative feel.
- **Tertiary (Cloud):** A subtle background wash used to differentiate surface areas without adding visual noise.
- **Neutral (Slate Gray):** Reserved for body text, borders, and secondary icons.

Accents should be used sparingly. Success, warning, and error states should follow standard functional color patterns (Emerald, Amber, Rose) but desaturated to match the professional tone of the system.

## Typography

The typography pairing leverages **Geist** for structural elements and **Inter** for long-form reading. 

- **Headlines:** Use Geist for a technical, precise appearance. Tracking is tightened on larger sizes to maintain a high-impact, "locked-in" look.
- **Body:** Inter is the workhorse, providing exceptional legibility at small sizes and high-density information environments.
- **Labels:** Use Geist Medium or SemiBold. Small labels (caps) should be used for category headers or metadata to create a distinct visual texture compared to body text.

## Layout & Spacing

This design system follows a strict **8px grid system**. All dimensions, padding, and margins must be multiples of 8 (with 4px used only for tight internal component spacing).

- **Grid Model:** A 12-column fluid grid for desktop, a 4-column grid for mobile.
- **Containers:** Max-width for content is 1280px.
- **Rhythm:** Generous vertical rhythm. Sections should be separated by at least `spacing.2xl` to maintain the minimalist "breathable" quality. 
- **Alignment:** Strict left-alignment for all text blocks to reinforce the systematic, professional feel.

## Elevation & Depth

Hierarchy is established primarily through **Crisp Outlines** and **Subtle Shadows**, rather than heavy color fills.

- **Level 0 (Base):** The primary background color.
- **Level 1 (Cards/Inputs):** Uses a 1px border (#E2E8F0) and a very soft, diffused shadow (Y: 2px, Blur: 4px, Opacity: 4%) to create a slight lift.
- **Level 2 (Dropdowns/Modals):** Uses a more pronounced shadow (Y: 8px, Blur: 16px, Opacity: 8%) with the same 1px border. 

Surfaces do not use gradients. Depth is "flat-stacked," meaning elements appear as physical layers of paper with clean edges.

## Shapes

The shape language is consistent and geometric. A standard radius of **8px (0.5rem)** is applied to almost all UI components to soften the high-contrast edges while maintaining a professional, structured appearance.

- **Standard (8px):** Buttons, Input fields, Cards.
- **Large (16px):** Modals, large featured sections.
- **Full (Pill):** Used exclusively for Status Badges/Chips to distinguish them from interactive buttons.

## Components

- **Buttons:** Primary buttons use a solid Indigo fill with white text. Secondary buttons use a white fill with a 1px Slate border. All buttons use 8px rounded corners and a Medium weight font.
- **Input Fields:** 1px border (#E2E8F0). On focus, the border transitions to Indigo with a subtle 2px outer glow (Primary color at 10% opacity).
- **Cards:** White background, 1px border, 8px radius. Padding should be generous (24px default).
- **Chips/Badges:** Pill-shaped. Use subtle background tints (e.g., 10% opacity of the functional color) with high-contrast text for status indicators.
- **Lists:** Use subtle 1px dividers between items. Active list items should be indicated by a 2px vertical Indigo line on the far left edge rather than a full background fill.
- **Data Tables:** Highly minimalist. No vertical lines; only horizontal 1px light gray dividers. Headers in Geist `label-sm` style.