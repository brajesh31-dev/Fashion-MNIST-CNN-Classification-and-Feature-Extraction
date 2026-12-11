# Accessibility

The interface uses native file inputs and buttons, labeled controls, a skip link, visible focus, status announcements, class score text and native progress elements. The architecture explorer exposes selection with aria-pressed. The canvas preview includes an accessible label.

Chromium desktop and mobile checks passed on the historical commit 54b64c0058617ffa2cfdd78f9bd34f924fadb792. Manual checks for contrast, screen readers, 200% zoom, reduced motion, file-control usability and other browsers remain necessary. No WCAG conformance claim is made.

Report the affected control, browser, viewport, assistive technology, steps and expected behavior.

Additional automated checks cover document language, main landmark and single H1, native form labels, unique element IDs, and 320-pixel reflow. Results require the new browser workflow to pass. These are targeted checks, not a complete WCAG audit.
